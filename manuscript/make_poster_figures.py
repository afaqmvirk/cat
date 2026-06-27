"""Generate poster-ready figures for the AMR Bias Auditor study.

Style:
- Bahnschrift Condensed (instanced from the Windows variable font at runtime).
- Green palette sampled from the requested swatch image.
- Transparent backgrounds (PNG); a white-background copy is also written.

Output: manuscript/figures/poster/*.png  (transparent)
        manuscript/figures/poster/white/*.png  (white background)
"""
import os
import tempfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

# --------------------------------------------------------------------------
# Palette (sampled from swatch image)
# --------------------------------------------------------------------------
PALE   = "#ECF8E8"   # very pale mint
LIGHT  = "#D5EECC"   # light green
MEDIUM = "#96DF7F"   # medium / bright green
DARK   = "#114600"   # dark forest green
MID    = "#4E8C3A"   # derived mid-green (between medium and dark) for contrast
INK    = "#0B2E00"   # near-black green for text

# --------------------------------------------------------------------------
# Font: instance Bahnschrift Condensed (wdth=75) regular + bold, then register
# --------------------------------------------------------------------------
def _ensure_bahnschrift_condensed():
    src = r"C:/Windows/Fonts/bahnschrift.ttf"
    if not os.path.exists(src):
        return False
    cache = os.path.join(tempfile.gettempdir(), "bahnschrift_condensed")
    os.makedirs(cache, exist_ok=True)
    for tag, wght, sub in (("reg", 400, "Regular"), ("bold", 700, "Bold")):
        out = os.path.join(cache, f"BahnschriftCondensed-{tag}.ttf")
        if not os.path.exists(out):
            f = TTFont(src)
            instantiateVariableFont(f, {"wght": wght, "wdth": 75.0}, inplace=True)
            for rec in f["name"].names:
                if rec.nameID in (1, 16):
                    rec.string = "Bahnschrift Condensed"
                if rec.nameID in (2, 17):
                    rec.string = sub
                if rec.nameID == 4:
                    rec.string = f"Bahnschrift Condensed {sub}"
                if rec.nameID == 6:
                    rec.string = f"BahnschriftCondensed-{sub}"
            f.save(out)
        fm.fontManager.addfont(out)
    return True

_ensure_bahnschrift_condensed()
FONT = "Bahnschrift Condensed" if any(
    f.name == "Bahnschrift Condensed" for f in fm.fontManager.ttflist
) else "Bahnschrift"

plt.rcParams.update({
    "font.family": FONT,
    "text.color": INK,
    "axes.edgecolor": DARK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.linewidth": 1.1,
    "svg.fonttype": "path",  # embed glyphs as vector paths (font-independent SVG)
    "axes.unicode_minus": False,
})

OUT = os.path.join(os.path.dirname(__file__), "figures", "poster")
OUT_WHITE = os.path.join(OUT, "white")
os.makedirs(OUT, exist_ok=True)
os.makedirs(OUT_WHITE, exist_ok=True)

TASKS = ["E. coli/Shigella\nciprofloxacin",
         "E. coli/Shigella\nceftriaxone",
         "S. enterica\nciprofloxacin"]
TASKS_SHORT = ["EC cipro", "EC cef", "SE cipro"]


def style_axes(ax, grid_axis="y"):
    ax.set_facecolor("none")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(DARK)
    ax.tick_params(length=0)
    ax.grid(axis=grid_axis, color=MEDIUM, alpha=0.35, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def save(fig, name):
    stem = os.path.splitext(name)[0]
    # transparent PNG + SVG
    fig.savefig(os.path.join(OUT, name), dpi=300, transparent=True,
                bbox_inches="tight", pad_inches=0.12)
    fig.savefig(os.path.join(OUT, stem + ".svg"), transparent=True,
                bbox_inches="tight", pad_inches=0.12)
    # white-background PNG + SVG
    fig.savefig(os.path.join(OUT_WHITE, name), dpi=300, transparent=False,
                facecolor="white", bbox_inches="tight", pad_inches=0.12)
    fig.savefig(os.path.join(OUT_WHITE, stem + ".svg"), transparent=False,
                facecolor="white", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def bar_labels(ax, bars, fmt="{:.2f}", dy=0.012, size=11, color=INK):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + dy, fmt.format(h),
                ha="center", va="bottom", fontsize=size, color=color, weight="bold")


# ==========================================================================
# Figure 1 — Headline: random vs metadata-stratified F1 (the money figure)
# ==========================================================================
def fig_audit_gap():
    import numpy as np
    cats = ["Random", "SNP\ncluster", "Country", "Source", "Isolation\ntype"]
    # logistic regression F1 per task
    data = {
        "E. coli/Shigella ciprofloxacin": [0.908, 0.905, 0.819, 0.856, 0.631],
        "E. coli/Shigella ceftriaxone":   [0.931, 0.914, 0.735, 0.958, 0.770],
        "S. enterica ciprofloxacin":      [0.957, 0.786, 0.551, 0.839, 0.762],
    }
    colors = [DARK, MID, MEDIUM]
    x = np.arange(len(cats))
    w = 0.26
    fig, ax = plt.subplots(figsize=(9.4, 5.2))
    style_axes(ax)
    for i, (task, vals) in enumerate(data.items()):
        bars = ax.bar(x + (i - 1) * w, vals, w, label=task, color=colors[i],
                      edgecolor=DARK, linewidth=0.8, zorder=3)
        bar_labels(ax, bars, size=9.5, dy=0.008)
    ax.axhline(0.75, color=DARK, ls=(0, (4, 3)), lw=1.2, alpha=0.7, zorder=2)
    ax.annotate("F1 0.75\nwarning line", xy=(4.45, 0.75), xytext=(4.62, 0.62),
                ha="left", va="center", fontsize=11.5, color=DARK, style="italic",
                arrowprops=dict(arrowstyle="-", color=DARK, lw=1.0))
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=13)
    ax.set_xlim(-0.55, 5.25)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Logistic regression F1", fontsize=15)
    ax.set_title("High random-split F1 hides metadata-stratified drops",
                 fontsize=20, weight="bold", color=DARK, pad=12)
    ax.legend(frameon=False, fontsize=12.5, loc="upper center", ncol=3,
              bbox_to_anchor=(0.5, -0.13), handlelength=1.4, columnspacing=1.6)
    save(fig, "01_audit_gap.png")


# ==========================================================================
# Figure 2 — Random-split F1 by model across tasks
# ==========================================================================
def fig_model_f1():
    import numpy as np
    models = ["Rule-based", "Logistic", "Random forest"]
    data = {
        "Rule-based":    [0.830, 0.653, 0.960],
        "Logistic":      [0.908, 0.931, 0.957],
        "Random forest": [0.897, 0.850, 0.953],
    }
    colors = [LIGHT, MEDIUM, DARK]
    x = np.arange(len(TASKS))
    w = 0.26
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    style_axes(ax)
    for i, m in enumerate(models):
        bars = ax.bar(x + (i - 1) * w, data[m], w, label=m, color=colors[i],
                      edgecolor=DARK, linewidth=0.8, zorder=3)
        bar_labels(ax, bars, size=10, dy=0.008)
    ax.set_xticks(x)
    ax.set_xticklabels(TASKS, fontsize=12.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Random-split F1", fontsize=15)
    ax.set_title("Random-split F1 by model", fontsize=20, weight="bold",
                 color=DARK, pad=12)
    ax.legend(frameon=False, fontsize=12, loc="lower center", ncol=3,
              bbox_to_anchor=(0.5, -0.30))
    save(fig, "02_model_f1.png")


# ==========================================================================
# Figure 3 — F1 drop (delta) lollipop, worst split per task
# ==========================================================================
def fig_delta():
    import numpy as np
    # (task, split, delta) using worst-affected split per task
    rows = [
        ("S. enterica cipro\ncountry held-out", 0.406),
        ("E. coli/Shigella cipro\nisolation held-out", 0.277),
        ("E. coli/Shigella cef\ncountry held-out", 0.196),
        ("S. enterica cipro\nisolation held-out", 0.195),
        ("S. enterica cipro\nSNP cluster", 0.171),
        ("E. coli/Shigella cef\nisolation held-out", 0.161),
        ("E. coli/Shigella cipro\ncountry held-out", 0.088),
    ]
    rows = sorted(rows, key=lambda r: r[1])
    labels = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    y = np.arange(len(rows))
    # color by severity
    def col(v):
        return DARK if v >= 0.25 else (MID if v >= 0.15 else MEDIUM)
    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    style_axes(ax, grid_axis="x")
    for yi, v in zip(y, vals):
        ax.plot([0, v], [yi, yi], color=col(v), lw=3, zorder=2)
        ax.scatter(v, yi, s=180, color=col(v), edgecolor=DARK, linewidth=1, zorder=3)
        ax.text(v + 0.006, yi, f"{v:.3f}", va="center", ha="left",
                fontsize=11, weight="bold", color=DARK)
    ax.axvline(0.15, color=DARK, ls=(0, (4, 3)), lw=1.1, alpha=0.7)
    ax.text(0.15, len(rows) - 0.4, " warning Δ = 0.15", color=DARK,
            fontsize=11, style="italic", va="top")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=11.5)
    ax.set_xlim(0, 0.47)
    ax.set_xlabel("F1 drop  (random  -  held-out)", fontsize=15)
    ax.set_title("Where random splits overstate performance",
                 fontsize=19, weight="bold", color=DARK, pad=12)
    save(fig, "03_f1_delta.png")


# ==========================================================================
# Figure 4 — SNP-cluster coverage by task (donuts)
# ==========================================================================
def fig_snp_coverage():
    cov = [0.430, 0.440, 0.969]
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.6))
    for ax, c, name in zip(axes, cov, TASKS_SHORT):
        ax.set_facecolor("none")
        wedges, _ = ax.pie([c, 1 - c], colors=[MEDIUM, PALE],
                           startangle=90, counterclock=False,
                           wedgeprops=dict(width=0.42, edgecolor=DARK, linewidth=1.2))
        ax.text(0, 0, f"{c*100:.0f}%", ha="center", va="center",
                fontsize=26, weight="bold", color=DARK)
        ax.set_title(name, fontsize=15, color=DARK, weight="bold", y=-0.10)
    fig.suptitle("SNP-cluster metadata coverage", fontsize=20, weight="bold",
                 color=DARK, y=1.04)
    save(fig, "04_snp_coverage.png")


# ==========================================================================
# Figure 5 — Dataset composition (stacked susceptible/resistant)
# ==========================================================================
def fig_composition():
    import numpy as np
    susc = [6519, 5672, 8827]
    resist = [1489, 1575, 755]
    y = np.arange(len(TASKS))[::-1]
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    style_axes(ax, grid_axis="x")
    b1 = ax.barh(y, susc, color=LIGHT, edgecolor=DARK, linewidth=0.9,
                 label="Susceptible", zorder=3)
    b2 = ax.barh(y, resist, left=susc, color=DARK, edgecolor=DARK, linewidth=0.9,
                 label="Resistant", zorder=3)
    for yi, s, r in zip(y, susc, resist):
        ax.text(s / 2, yi, f"{s:,}", ha="center", va="center",
                fontsize=11, color=INK, weight="bold")
        ax.text(s + r / 2, yi, f"{r:,}", ha="center", va="center",
                fontsize=11, color="white", weight="bold")
        ax.text(s + r + 120, yi, f"{r/(s+r)*100:.1f}% R", ha="left", va="center",
                fontsize=11, color=DARK, weight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([t.replace("\n", " ") for t in TASKS], fontsize=12.5)
    ax.set_xlim(0, 10800)
    ax.set_xlabel("Isolates", fontsize=15)
    ax.set_title("Dataset composition & class imbalance", fontsize=20,
                 weight="bold", color=DARK, pad=12)
    ax.legend(frameon=False, fontsize=12.5, loc="upper center", ncol=2,
              bbox_to_anchor=(0.5, -0.18), handlelength=1.4, columnspacing=2.0)
    save(fig, "05_composition.png")


# ==========================================================================
# Figure 6 — Top logistic coefficients per task (small multiples)
# ==========================================================================
def fig_coeffs():
    data = {
        "E. coli/Shigella cipro": [("qnrB19", 4.60), ("qnrS1", 4.42),
                                   ("gyrA_S83L", 3.47), ("qnrS2", 2.22),
                                   ("gyrA_D87G", 2.21)],
        "E. coli/Shigella cef":   [("blaCMY-2", 7.09), ("blaCTX-M-1", 5.69),
                                   ("blaCMY", 5.22), ("blaCTX-M-27", 4.92),
                                   ("blaCTX-M-55", 4.57)],
        "S. enterica cipro":      [("gyrA_D87Y", 7.16), ("qnrB19", 6.32),
                                   ("gyrA_S83F", 4.82), ("gyrA_S83Y", 3.66),
                                   ("floR2", 2.81)],
    }
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.0))
    import numpy as np
    for ax, (task, rows) in zip(axes, data.items()):
        style_axes(ax, grid_axis="x")
        feats = [r[0] for r in rows][::-1]
        vals = [r[1] for r in rows][::-1]
        y = np.arange(len(feats))
        bars = ax.barh(y, vals, color=MEDIUM, edgecolor=DARK, linewidth=0.9, zorder=3)
        for yi, v in zip(y, vals):
            ax.text(v + 0.08, yi, f"{v:.2f}", va="center", ha="left",
                    fontsize=10.5, weight="bold", color=DARK)
        ax.set_yticks(y)
        ax.set_yticklabels(feats, fontsize=12, fontstyle="italic")
        ax.set_xlim(0, max(vals) * 1.22)
        ax.set_title(task, fontsize=14.5, weight="bold", color=DARK, pad=8)
        ax.set_xlabel("Coefficient", fontsize=12)
    fig.suptitle("Top resistance markers learned by logistic regression",
                 fontsize=20, weight="bold", color=DARK, y=1.06)
    save(fig, "06_top_coefficients.png")


if __name__ == "__main__":
    fig_audit_gap()
    fig_model_f1()
    fig_delta()
    fig_snp_coverage()
    fig_composition()
    fig_coeffs()
    print("Figures written to:", OUT)
    for f in sorted(os.listdir(OUT)):
        if f.endswith(".png"):
            print("  ", f)
