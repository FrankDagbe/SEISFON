"""File checks: are the raw inputs in data/raw under their new names? And a catalogue of every dataset (what it is, former name)."""
from . import paths as P


def check_raw():
    ok = True
    for key, (new, old_names, what) in P.RAW_FILES.items():
        p = P.RAW / new
        if p.exists():
            print(f"[ok]      {new}")
        else:
            ok = False
            olds = [o for o in old_names if (P.RAW / o).exists()]
            print(f"[rename]  {olds[0]}  ->  {new}" if olds else f"[missing] {new}   ({what})")
    print("all raw inputs found" if ok else "\nraw files are only needed when REBUILD_DATA = True: rename / copy them into data/raw, then re-run this cell")
    return ok


def catalogue():
    print("RAW INPUTS (data/raw)")
    for key, (new, old, what) in P.RAW_FILES.items():
        print(f"  {new}\n      {what}\n      former name: {', '.join(old) if old else 'unchanged'}")
    print("\nPRODUCED DATASETS")
    for key, (p, what, former) in P.FILES.items():
        size = f"{p.stat().st_size / 1e6:.1f} MB" if p.exists() else "not built"
        print(f"  {p.relative_to(P.ROOT)}  [{size}]\n      {what}\n      former name: {former}")
