"""Supplementary figures S1-S7 of the SEISFON letter, drawn from supplementary_values.csv alone.

    python plot_supplementary.py                      # reads ../results/supplementary_values.csv, writes to ./figures
    python plot_supplementary.py values.csv out_dir   # or give the file and the folder

Needs only numpy, pandas and matplotlib. The CSV holds one row per earthquake and group (no station, no record):
    figure, panel, group_order, group, series, kind (earthquake | whole_set | group), earthquake, country, magnitude, value

R2 is the score of Figs. 2(c) and 2(d) of the letter: the squared ln error of an earthquake divided by the variance of the recorded
values over all test records at the same observation window (and ordinate), averaged, and taken from 1.
Every box is drawn across the test earthquakes: box = 25th to 75th percentile, white line = median, whiskers = the furthest values
within 1.5 times that span, outliers not drawn; a down arrow marks a whisker that continues below the axis.

  S1  R2 against the observation window t_w at PGA, Sa(0.5 s) and Sa(1.0 s)
  S2  R2 against epicentral distance and against distance to the centroid of the hull of triggered stations
  S3  mean absolute error (ln) against distance to that centroid
  S4  mean absolute error of ln PGA against distance from the edge of that hull, by time range
  S5  R2 and RMSE of each test earthquake by magnitude bin, SEISFON beside kriging with station history
  S6  the same by country
  S7  R2 against t_w, SEISFON beside kriging with station history and inverse-distance weighting
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

# ---- settings ----
RUN = ("S1", "S2", "S3", "S4", "S5", "S6", "S7")        # which figures to draw
FONTS = dict(tick=6.8, label=7.8, legend=5.8)           # points, as in Fig. 2 of the letter
W1, W2 = 3.5, 7.16                                      # one column and two columns, inches
R2_LABEL = r"$R^2$"                                     # label of every R2 axis
TW_LABEL = r"$t_w$ (s)"                                 # label of every time axis
R2_CUT = 0.0                                            # nothing is drawn below this R2
LINE = 0.35                                             # thickness of box outlines and whiskers, points
S4_MIN_EQ = 3                                           # S4: a box needs at least this many earthquakes; below it only the dot of the whole set
DOTS = False                                            # S5, S6: every earthquake as a small marker over its box (circle Chile, triangle Japan)
DISTANCE_LABEL_EVERY = 2                                # S2, S3: a label under every this many distance groups

BLUE, ORANGE, TEAL, MAGENTA, INK = "#1f5a93", "#d97823", "#2a9d8f", "#a13a71", "#262626"
REDS = ("#eba693", "#c8553d", "#8f1d21", "#3a0d10")
COLOR = {"PGA": BLUE, "Sa(0.5 s)": TEAL, "Sa(1.0 s)": MAGENTA, "Interpolation": BLUE, "Extrapolation": ORANGE,
         "SEISFON": BLUE, "Kriging with station history": ORANGE, "IDW": TEAL}
SERIES_ORDER = ["PGA", "Sa(0.5 s)", "Sa(1.0 s)", "Interpolation", "Extrapolation", "3–15 s", "18–33 s", "36–60 s", "EoS", "SEISFON", "Kriging with station history", "IDW"]   # order of the series within a group and in the key
SHOW = {"Sa(0.5 s)": r"$S_a(T=0.5$ s$)$", "Sa(1.0 s)": r"$S_a(T=1.0$ s$)$"}
F = FONTS
STY = {"font.family": "serif", "font.serif": ["TeX Gyre Termes", "Times New Roman", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": F["tick"],
       "axes.labelsize": F["label"], "axes.titlesize": F["label"], "xtick.labelsize": F["tick"], "ytick.labelsize": F["tick"], "legend.fontsize": F["legend"], "axes.linewidth": 0.6,
       "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK, "xtick.direction": "out", "ytick.direction": "out", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
       "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK, "text.color": INK, "axes.grid": True, "grid.color": "0.85",
       "grid.linestyle": ":", "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False, "legend.handletextpad": 0.3, "legend.borderaxespad": 0.3, "legend.labelspacing": 0.22,
       "legend.columnspacing": 1.0, "legend.handlelength": 1.1, "savefig.dpi": 600, "pdf.fonttype": 42, "figure.constrained_layout.use": True}
TP = list(range(20)) + [21]                              # x position of the 21 observation windows; EoS after the // break
ARROW = [(-1, 0), (1, 0), (0, -1.8), (-1, 0)]


def box(ax, x, v, col, w, cut=None, whole=None, min_n=1):
    """One box across earthquakes. Returns [(x, lowest drawn, highest drawn)]."""
    v = np.asarray(v, float); v = v[np.isfinite(v)]; c_ = -np.inf if cut is None else cut
    dot = lambda: ax.plot([x], [whole], ls="none", marker="o", ms=2.2, mfc="white", mec=INK, mew=0.35, zorder=6)
    has = whole is not None and np.isfinite(whole) and whole >= c_
    if len(v) < max(min_n, 1):
        if has: dot(); return [(x, whole, whole)]
        return []
    q1, md, q3 = np.percentile(v, [25, 50, 75]); iq = q3 - q1; wl, wh = v[v >= q1 - 1.5 * iq].min(), v[v <= q3 + 1.5 * iq].max(); kw = dict(color=INK, linewidth=LINE, zorder=3, solid_capstyle="butt")
    rect = ax.add_patch(Rectangle((x - w / 2, max(q1, c_)), w, q3 - max(q1, c_), facecolor=col, edgecolor=INK, linewidth=LINE * 0.8, zorder=3)) if q3 > c_ else None
    cap = w * 0.3
    if wh > max(q3, c_): ax.plot([x, x], [max(q3, c_), wh], **kw)
    if wh > c_: ax.plot([x - cap, x + cap], [wh, wh], **kw)
    if q1 > c_: ax.plot([x, x], [max(wl, c_), q1], **kw)
    if wl >= c_: ax.plot([x - cap, x + cap], [wl, wl], **kw)
    else: ax.plot([x], [c_], ls="none", marker=ARROW, ms=2.8, mfc=col, mec=INK, mew=LINE * 0.7, clip_on=False, zorder=7)
    if md > c_ and rect is not None: ax.plot([x - w / 2, x + w / 2], [md, md], color="white", linewidth=max(LINE * 1.8, 0.6), zorder=4, solid_capstyle="butt")[0].set_clip_path(rect)
    if has: dot()
    return [(x, max(wl, c_), max(wh, c_))]


def time_axis(ax, labels):
    ax.set_xticks(TP); ax.set_xticklabels(labels); ax.set_xlim(-0.7, 21.7); ax.set_xlabel(TW_LABEL); ax.grid(axis="x", visible=False)
    tr = blended_transform_factory(ax.transData, ax.transAxes); ax.add_patch(Rectangle((19.75, -0.02), 0.5, 0.04, transform=tr, color="white", clip_on=False, zorder=5))
    for xx in (19.8, 20.2): ax.plot([xx - 0.12, xx + 0.12], [-0.03, 0.03], transform=tr, color=INK, lw=0.6, clip_on=False, zorder=6)


def ylim(ax, drawn, step, lo_cap=None, hi_cap=None, room=0.22):
    """y limits that hug what is drawn, with `room` (share of the height) kept free at the bottom for the key."""
    vals = np.asarray([v for d in drawn for v in d[1:]], float); lo, hi = np.nanmin(vals), np.nanmax(vals); span = max(hi - lo, 1e-9)
    lo2 = np.floor((lo - room * span / (1 - room)) / step) * step; hi2 = np.ceil((hi + 0.04 * span) / step) * step
    if lo_cap is not None: lo2 = max(lo2, lo_cap)
    if hi_cap is not None: hi2 = min(hi2, hi_cap)
    ax.set_ylim(lo2, max(hi2, lo2 + step))


def key(ax, handles, drawn, order=("lower right", "upper right", "upper left", "lower left", "upper center", "lower center"), ncol=1):
    """Key in the first corner that no box reaches."""
    fig = ax.figure; fig.canvas.draw(); bb = ax.get_position(); wpt, hpt = bb.width * fig.get_figwidth() * 72, bb.height * fig.get_figheight() * 72
    rows = int(np.ceil(len(handles) / ncol)); lw = ncol * (max(len(h.get_label()) for h in handles) * 0.5 * F["legend"] + 16) / wpt; lh = (rows * 1.35 * F["legend"] + 6) / hpt
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim(); fx = lambda v: (v - x0) / (x1 - x0); fy = lambda v: (v - y0) / (y1 - y0); items = [(fx(d[0]), fy(d[1]), fy(d[2])) for d in drawn]
    def free(loc):
        ya, yb = (0.0, lh) if "lower" in loc else (1 - lh, 1.0); xa, xb = (1 - lw, 1.0) if "right" in loc else (0.0, lw) if "left" in loc else (0.5 - lw / 2, 0.5 + lw / 2)
        return not any(xa - 0.02 <= px <= xb + 0.02 and lo <= yb and hi >= ya for px, lo, hi in items)
    return ax.legend(handles=handles, loc=next((l_ for l_ in order if free(l_)), "best"), ncol=ncol)


def tag(ax, s): ax.text(0.0, 1.03, s, transform=ax.transAxes, fontsize=F["label"], fontweight="bold", ha="left", va="bottom")
def patch(name, col=None): return Patch(facecolor=col or COLOR[name], edgecolor=INK, lw=0.3, label=SHOW.get(name, name))


class Panel:
    """The rows of one panel: its groups in order, its series in order of first appearance, and the values of every box."""
    def __init__(self, V, fig, panel=""):
        d = V[(V.figure == fig) & (V.panel.fillna("").astype(str) == panel)]; assert len(d), f"no rows for {fig}{panel} in the file"
        g = d.drop_duplicates("group_order").sort_values("group_order"); self.groups = list(g.group_order); self.labels = [str(x) for x in g.group]
        e = d[d.kind == "earthquake"]; self.series = sorted(dict.fromkeys(e.series), key=lambda x: SERIES_ORDER.index(x) if x in SERIES_ORDER else len(SERIES_ORDER)); self.e = e; self.w = d[d.kind == "whole_set"]
    def values(self, go, s): return self.e[(self.e.group_order == go) & (self.e.series == s)]
    def whole(self, go, s):
        r = self.w[(self.w.group_order == go) & (self.w.series == s)]; return float(r.value.iloc[0]) if len(r) else None


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf"); fig.savefig(out / f"{name}.png", dpi=600); plt.close(fig); print("saved", name)


def boxes(ax, P, xs, width, cut=None, min_n=1, colors=None, whole=False):
    """All boxes of a panel: at position xs[i] of group i, its series side by side."""
    k = len(P.series); step = width / k; rg = []
    for x0, go in zip(xs, P.groups):
        for j, s in enumerate(P.series):
            v = P.values(go, s).value.to_numpy(); wh = P.whole(go, s) if whole else None
            if len(v) or wh is not None: rg += box(ax, x0 + (j - (k - 1) / 2) * step, v, (colors or COLOR)[s], step * 0.85, cut=cut, whole=wh, min_n=min_n)
    return rg


def fig_time(V, out, fig, name):                                                          # S1, S7
    P = Panel(V, fig); assert len(P.groups) == 21, f"{fig}: 21 observation windows expected"
    with plt.rc_context(STY):
        f, ax = plt.subplots(figsize=(W2, 2.3)); rg = boxes(ax, P, TP, 0.81, cut=R2_CUT)
        time_axis(ax, P.labels); ax.set_ylim(R2_CUT, 1.0); ax.set_ylabel(R2_LABEL); key(ax, [patch(s) for s in P.series], rg); save(f, out, name)


def distance_axis(ax, P):
    n = len(P.groups); ax.set_xlim(-0.7, n - 0.3); ax.set_xticks(np.arange(n)[::DISTANCE_LABEL_EVERY]); ax.grid(axis="x", visible=False)
    ax.set_xticklabels(P.labels[::DISTANCE_LABEL_EVERY], rotation=45, ha="right", rotation_mode="anchor")


def fig_s2(V, out):
    Pa, Pb = Panel(V, "S2", "a"), Panel(V, "S2", "b")
    with plt.rc_context(STY):
        f, axs = plt.subplots(1, 2, figsize=(W2, 2.5), sharey=True)
        for ax, P, xl, tg in zip(axs, (Pa, Pb), (r"$R_{\mathrm{epi}}$ (km)", r"$R_{\mathrm{cen}}$ (km)"), ("(a)", "(b)")):
            rg = boxes(ax, P, range(len(P.groups)), 0.8, cut=R2_CUT); distance_axis(ax, P); ax.set_xlabel(xl); tag(ax, tg)
        axs[0].set_ylabel(R2_LABEL); axs[0].set_ylim(R2_CUT, 1.0); key(axs[1], [patch(s) for s in Pb.series], rg); save(f, out, "S2_r2_distance")


def fig_s3(V, out):
    P = Panel(V, "S3")
    with plt.rc_context(STY):
        f, ax = plt.subplots(figsize=(W1, 2.4)); rg = boxes(ax, P, range(len(P.groups)), 0.8); distance_axis(ax, P); ylim(ax, rg, 0.1, lo_cap=0.0, room=0.0)
        ax.set_ylabel("MAE (ln)"); ax.set_xlabel(r"$R_{\mathrm{cen}}$ (km)"); key(ax, [patch(s) for s in P.series], rg, order=("upper right", "upper left", "upper center", "lower right")); save(f, out, "S3_mae_rcen")


def fig_s4(V, out):
    P = Panel(V, "S4"); n = len(P.groups); n_in = sum("inside" in l for l in P.labels); cols = {s: REDS[j % len(REDS)] for j, s in enumerate(P.series)}
    with plt.rc_context(STY):
        f, ax = plt.subplots(figsize=(W2, 2.5))
        ax.axvspan(-0.6, n_in - 0.5, color="#eef4f3", zorder=0, lw=0); ax.axvspan(n_in - 0.5, n - 0.4, color="#f8f2ec", zorder=0, lw=0); ax.axvline(n_in - 0.5, color=INK, lw=0.5, zorder=1)
        rg = boxes(ax, P, range(n), 0.8, min_n=S4_MIN_EQ, colors=cols, whole=True)
        ax.set_xlim(-0.6, n - 0.4); ax.set_xticks(range(n)); ax.set_xticklabels(P.labels, rotation=20, ha="right", rotation_mode="anchor"); ax.grid(axis="x", visible=False)
        ylim(ax, rg, 0.2, lo_cap=0.0, room=0.0); ax.set_ylabel("MAE of ln PGA"); ax.set_xlabel("Distance of the masked station from the edge of the active hull")
        h = [patch(s, cols[s]) for s in P.series] + [Line2D([], [], ls="none", marker="o", ms=2.6, mfc="white", mec=INK, mew=0.35, label="Whole set")]
        f.legend(handles=h, loc="outside upper left", ncol=len(h)); save(f, out, "S4_mae_pga_hull_edge")


def fig_pair(V, out, fig, name, width):                                                    # S5, S6
    with plt.rc_context(STY):
        f, axs = plt.subplots(1, 2, figsize=(width, 2.3)); rgs = []
        for ax, pn, yl in zip(axs, ("a", "b"), (R2_LABEL, "RMSE (ln)")):
            P = Panel(V, fig, pn); k = len(P.series); cut = R2_CUT if pn == "a" else None; rg = []
            for q, go in enumerate(P.groups):
                for j, s in enumerate(P.series):
                    d = P.values(go, s).sort_values("magnitude"); v = d.value.to_numpy(); x = q + (j - (k - 1) / 2) * 0.36; rg += box(ax, x, v, COLOR[s], 0.30, cut=cut)
                    if DOTS and len(v):
                        xs = x + (np.linspace(-0.09, 0.09, len(v)) if len(v) > 1 else np.zeros(1))
                        for xx, yy, cc in zip(xs, v, d.country):
                            if cut is None or yy >= cut: ax.plot([xx], [yy], ls="none", marker="o" if cc == "Chile" else "^", ms=1.9, mfc="white", mec=INK, mew=0.3, zorder=6)
                        rg += [(x, float(v.min()), float(v.max()))]
            n_ = [P.values(go, P.series[0]).earthquake.nunique() for go in P.groups]
            ax.set_xticks(range(len(P.groups))); ax.set_xticklabels([f"{l}\n($n$ = {m})" for l, m in zip(P.labels, n_)]); ax.set_xlim(-0.6, len(P.groups) - 0.4); ax.grid(axis="x", visible=False)
            ax.set_ylabel(yl); tag(ax, f"({pn})"); rgs.append(rg)
        ylim(axs[0], rgs[0], 0.1, lo_cap=R2_CUT, hi_cap=1.0, room=0.30); ylim(axs[1], rgs[1], 0.1, lo_cap=0.0, room=0.0)
        h = [patch(s) for s in P.series] + ([Line2D([], [], ls="none", marker=m, ms=2.4, mfc="white", mec=INK, mew=0.3, label=l) for m, l in (("o", "Chile"), ("^", "Japan"))] if DOTS else [])
        key(axs[0], h, rgs[0], order=("lower right", "lower left", "lower center", "upper right")); save(f, out, name)


def main(values=None, out="figures"):
    here = Path(__file__).resolve().parent
    if values is None: values = next((p for p in (here / "supplementary_values.csv", here.parent / "results" / "supplementary_values.csv") if p.exists()), here / "supplementary_values.csv")
    values = Path(values); out = Path(out); out = out if out.is_absolute() else here / out; out.mkdir(parents=True, exist_ok=True)
    assert values.exists(), f"values file not found: {values.name}"
    V = pd.read_csv(values, dtype={"earthquake": str, "panel": str, "group": str, "series": str, "country": str}); V["panel"] = V.panel.fillna("")
    draw = {"S1": lambda: fig_time(V, out, "S1", "S1_r2_time_three_ordinates"), "S2": lambda: fig_s2(V, out), "S3": lambda: fig_s3(V, out), "S4": lambda: fig_s4(V, out),
            "S5": lambda: fig_pair(V, out, "S5", "S5_by_magnitude", W2), "S6": lambda: fig_pair(V, out, "S6", "S6_by_country", W1), "S7": lambda: fig_time(V, out, "S7", "S7_r2_time_benchmarks")}
    for k in RUN:
        if k in set(V.figure): draw[k]()
        else: print(k, "is not in the file")
    print("figures written to the folder", out.name)


if __name__ == "__main__":
    matplotlib.use("Agg"); main(*(sys.argv[1:3] or [None]))
