"""Step 1: read the step-4 workbooks (inside the zips) into arrays, the end-of-shaking summary per record, and Japan Vs30."""
import io, zipfile, pickle, numpy as np, pandas as pd, openpyxl
from multiprocessing import Pool
from . import paths as P


def _read_one(args):
    """One earthquake workbook -> dict(eq, sheets=periods, ids, repi, hdr, mags, Y[stations, 21 times, 86 periods])."""
    zpath, name = args
    wb = openpyxl.load_workbook(io.BytesIO(zipfile.ZipFile(zpath).read(name)), read_only=True, data_only=True)
    out = dict(eq=name.split("/")[-1][:-5], sheets=wb.sheetnames, problems=[])
    arrs, ids0, repi0, hdr0, mags = [], None, None, None, []
    for s in wb.sheetnames:                                  # one sheet per period: "0" = PGA ... "5"
        v = list(wb[s].iter_rows(values_only=True))
        mags.append(v[0][1] if len(v[0]) > 1 else None)      # row 1: magnitude
        hdr = list(v[1])                                     # row 2: StationID, Repi_km, 3, 6, ..., 60, EoS
        rows = [r for r in v[2:] if r and r[0] is not None]
        ids = [str(r[0]).split(".")[0] for r in rows]; rep = [r[1] for r in rows]
        if ids0 is None: ids0, repi0, hdr0 = ids, rep, hdr
        else:
            if ids != ids0: out["problems"].append(f"sheet {s}: station order differs")
            if hdr != hdr0: out["problems"].append(f"sheet {s}: header differs")
        A = np.full((len(rows), len(hdr) - 2), np.nan)
        for i, r in enumerate(rows):
            for j in range(A.shape[1]):
                try: A[i, j] = float(r[2 + j])
                except (TypeError, ValueError, IndexError): pass
        arrs.append(A)
    same = len({a.shape for a in arrs}) == 1
    out["Y"] = np.stack(arrs, 2) if same else None
    out["ids"], out["repi"], out["hdr"], out["mags"] = ids0, repi0, hdr0, mags
    return out


def read_zip(zpath, workers=4):
    names = [n for n in zipfile.ZipFile(zpath).namelist() if n.endswith(".xlsx")]
    with Pool(workers) as pool:
        return list(pool.imap_unordered(_read_one, [(str(zpath), n) for n in names], chunksize=4))


def eos_table(recs):
    """End of shaking per record: PGA, Sa(0.01 s), max Sa over periods, growth EoS/60 s (PGA)."""
    rows = []
    for r in recs:
        for i, s in enumerate(r["ids"]):
            y = r["Y"][i]
            rows.append((r["eq"], s, r["repi"][i], r["mags"][0], y[-1, 0], y[-1, 1], np.nanmax(y[-1]), y[-1, 0] / max(y[-2, 0], 1e-10) if y[-2, 0] == y[-2, 0] else np.nan))
    return pd.DataFrame(rows, columns=["eq", "sid", "repi", "mag", "pga", "sa001", "maxsa", "grow"])


def main(workers=4):
    for key, sp, eo in (("spectra_jp", "spec_jp", "eos_jp"), ("spectra_cl", "spec_cl", "eos_cl")):
        recs = read_zip(P.raw(key), workers)
        bad = [r["eq"] for r in recs if r["Y"] is None or r["problems"]]
        pickle.dump(recs, open(P.f(sp), "wb"))
        eos_table(recs).to_csv(P.f(eo), index=False)
        print(f"{P.RAW_FILES[key][0]}: {len(recs)} earthquakes, {sum(len(r['ids']) for r in recs)} records | workbooks with problems: {len(bad)}")
    # Japan Vs30 per station (RotD50 sheet, first 2 rows = header + units)
    V = pd.read_excel(P.raw("rotd_jp"), sheet_name="RotD50", usecols=["ID", "Station ID", "Station Code", "Location", "Vs30", "Station Lat", "Station Long"], dtype=str)
    V.to_csv(P.f("vs30_jp"), index=False); print(f"Japan Vs30 table: {len(V) - 1} rows")
