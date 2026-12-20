"""
Draw the paper's results figures (Figs. 2-6) from the notebook's own output files.
Usage: python paper_figures.py <OUT folder> [folder for the figures, default OUT]
Reads:  results.json, robustness_results.json, extra_results.json, E2_count_by_experience_band.csv
Writes: paper_fig2_items.png, paper_fig3_adjusted_or.png, paper_fig4_experience_gradient.png,
        paper_fig5_rq2_groups.png, paper_fig6_rq2_equivalence.png
Fig. 1 (study design) is drawn in the LaTeX source.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("out")
FIG = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
FIG.mkdir(parents=True, exist_ok=True)
R = json.loads((OUT / "results.json").read_text())
RB = json.loads((OUT / "robustness_results.json").read_text())
X = json.loads((OUT / "extra_results.json").read_text())
BANDS = pd.read_csv(OUT / "E2_count_by_experience_band.csv")

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 9.5, "axes.labelsize": 9.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 8.5, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
    "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})
W = 5.0                                              # final width in the paper (inches)
JC, SC = "#D9822B", "#2E6A9E"                        # junior, senior
ITEMS = ["Hard_To_Understand_AI_Code", "Debugging_AI_Code_Takes_Longer",
         "AI_Solutions_Almost_Right", "Less_Confident_Problem_Solving"]
SHORT = {"Hard_To_Understand_AI_Code": "Hard to understand",
         "Debugging_AI_Code_Takes_Longer": "Longer debugging",
         "AI_Solutions_Almost_Right": "Almost correct",
         "Less_Confident_Problem_Solving": "Reduced confidence"}
ISTYLE = {"Hard_To_Understand_AI_Code": ("#0072B2", "o"), "Debugging_AI_Code_Takes_Longer": ("#D55E00", "s"),
          "AI_Solutions_Almost_Right": ("#009E73", "^"), "Less_Confident_Problem_Solving": ("#CC79A7", "D")}

def letter(ax, s, dx=-0.16):
    ax.text(dx, 1.06, s, transform=ax.transAxes, fontweight="bold", fontsize=10.5, va="bottom")

def save(fig, name):
    fig.savefig(FIG / name); plt.close(fig); print("saved", FIG / name)

# ---------- Fig. 2: item percentages by experience group ----------
pct = {r["Experience_Group"]: r for r in R["descriptives"]["indicator_percent"]}
nn = {r["Experience_Group"]: r["count"] for r in R["descriptives"]["Comprehension_Cost_Index_0_4"]}
order = ["Less_Confident_Problem_Solving", "Hard_To_Understand_AI_Code",
         "Debugging_AI_Code_Takes_Longer", "AI_Solutions_Almost_Right"]
fig, ax = plt.subplots(figsize=(W, 2.6))
y = np.arange(len(order))[::-1]; h = 0.36
for g, col, hatch, off in [("Junior", JC, None, h / 2), ("Senior", SC, "////", -h / 2)]:
    vals = [pct[g][it] for it in order]
    ax.barh(y + off, vals, h, color=col if hatch is None else "white", edgecolor=col, hatch=hatch, lw=1,
            label=f"{g} (n = {nn[g]:,})")
    for yy, v in zip(y + off, vals):
        ax.text(v + 1, yy, f"{v:.1f}", va="center", fontsize=7.5, color="#222222")
ax.set_yticks(y, [SHORT[it] for it in order]); ax.tick_params(axis="y", length=0)
ax.set_xlim(0, 92); ax.set_xlabel("Respondents reporting the difficulty (%)")
ax.set_title("Juniors report three of four difficulties more often")
ax.legend(loc="upper right")
save(fig, "paper_fig2_items.png")

# ---------- Fig. 3: crude and adjusted junior-vs-senior odds ratios ----------
r1 = {d["item"]: d for d in RB["R1_item_logistic"]}
fig, ax = plt.subplots(figsize=(W, 2.5))
ax.set_xscale("log"); ax.axvline(1, color="#555555", lw=0.8, ls=":")
for k, it in enumerate(order):
    yy = len(order) - 1 - k
    for key, dy, mfc, lab in [("crude", 0.15, "white", "Crude"), ("adjusted", -0.15, "#222222", "Adjusted for controls")]:
        o = r1[it][key]
        ax.plot(o["CI95"], [yy + dy] * 2, color="#222222", lw=1.1)
        ax.plot(o["OR"], yy + dy, "o", ms=5.5, mfc=mfc, mec="#222222", mew=1.2, label=lab if k == 0 else None)
        ax.text(o["CI95"][1] * 1.04, yy + dy, f"{o['OR']:.2f}", va="center", fontsize=7.5, color="#222222")
ax.set_yticks(range(len(order))[::-1], [SHORT[it] for it in order]); ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_xticks([0.5, 0.75, 1, 1.5, 2, 3]); ax.set_xticklabels(["0.5", "0.75", "1", "1.5", "2", "3"]); ax.minorticks_off()
ax.set_xlim(0.5, 4.2); ax.set_ylim(-0.6, len(order) - 0.4)
ax.set_xlabel("Junior vs. senior odds ratio (log scale)")
ax.set_title("Differences persist after adjustment")
ax.legend(loc="lower right", handletextpad=0.3)
save(fig, "paper_fig3_adjusted_or.png")

# ---------- Fig. 4: experience gradient ----------
b = BANDS; x = np.arange(len(b))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 2.5), gridspec_kw={"wspace": 0.5})
a1.errorbar(x, b["mean"], yerr=[b["mean"] - b["ci_low"], b["ci_high"] - b["mean"]], fmt="o-",
            color="#333333", ms=4, lw=1.2, capsize=2.5)
a1.set_xticks(x, b["band"].astype(str)); a1.set_ylim(1.32, 2.08); a1.set_yticks([1.4, 1.6, 1.8, 2.0])
a1.set_ylabel("Mean difficulties (0-4)"); a1.set_xlabel("Years of experience"); a1.set_title("Mean count")
a1.margins(x=0.08); letter(a1, "a", -0.3)
for it in ITEMS:
    col, mk = ISTYLE[it]; v = b[f"{it}_pct"].values
    a2.plot(x, v, marker=mk, color=col, lw=1.2, ms=3.8)
    dy = {"Less_Confident_Problem_Solving": 5, "Hard_To_Understand_AI_Code": -5}.get(it, 0)
    a2.annotate(SHORT[it], (x[-1], v[-1]), xytext=(5, dy), textcoords="offset points", va="center",
                fontsize=7.5, color=col)
a2.set_xticks(x, b["band"].astype(str)); a2.set_ylim(0, 88); a2.set_yticks([0, 20, 40, 60, 80])
a2.set_xlim(-0.3, len(b) - 0.7); a2.set_ylabel("Respondents reporting (%)"); a2.set_xlabel("Years of experience")
a2.set_title("Each difficulty"); letter(a2, "b", -0.3)
save(fig, "paper_fig4_experience_gradient.png")

# ---------- Fig. 5: RQ2 group percentages ----------
cells = pd.DataFrame(R["rq3_cells"])
fig, axs = plt.subplots(1, 2, figsize=(W, 2.5), gridspec_kw={"wspace": 0.45})
for ax, col_, title, ylim, L in [(axs[0], "hard_pct", "Hard to understand", (0, 35), "a"),
                                 (axs[1], "debug_pct", "Longer debugging", (20, 70), "b")]:
    for g, c, mk, ls in [("Junior", JC, "o", "-"), ("Senior", SC, "s", "--")]:
        s = cells[cells.Experience_Group == g].set_index("AI_Code_Writing_Delegation").loc[
            ["Partial_Delegation", "High_Delegation"], col_]
        ax.plot([0, 1], s.values, marker=mk, ls=ls, color=c, lw=1.4, ms=5)
        ax.annotate(g, (1, s.values[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=7.5, color=c)
    ax.set_xticks([0, 1], ["Partial", "High"]); ax.set_xlim(-0.3, 1.45); ax.set_ylim(*ylim)
    ax.set_xlabel("Delegation level"); ax.set_title(title); letter(ax, L, -0.25)
axs[0].set_ylabel("Respondents reporting (%)")
save(fig, "paper_fig5_rq2_groups.png")

# ---------- Fig. 6: RQ2 interactions with equivalence bounds ----------
r4 = RB["R4_interaction_with_controls"]; eq = X["E3_rq2_sensitivity"]["equivalence"]
fig, ax = plt.subplots(figsize=(W, 2.5))
ax.set_xscale("log")
ax.axvspan(0.5, 2.0, color="#E6E6E6", zorder=0, lw=0); ax.axvspan(1 / 1.5, 1.5, color="#C9C9C9", zorder=0, lw=0)
ax.axvline(1, color="#555555", lw=0.8, ls=":", zorder=1)
ys = np.arange(len(ITEMS))[::-1]
for yy, it in zip(ys, ITEMS):
    ax.plot(r4[it]["interaction"]["CI95"], [yy, yy], color="#222222", lw=0.9, zorder=2)
    ax.plot(eq[it]["CI90"], [yy, yy], color="#222222", lw=3.2, solid_capstyle="butt", zorder=3)
    ax.plot(r4[it]["interaction"]["OR"], yy, "o", ms=5.5, mfc="white", mec="#222222", mew=1.2, zorder=4)
ax.set_yticks(ys, [SHORT[it] for it in ITEMS]); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
ax.set_ylim(-1.15, len(ITEMS) - 0.25); ax.set_xlim(0.4, 2.6)
ax.set_xticks([0.5, 0.67, 1, 1.5, 2]); ax.set_xticklabels(["0.5", "0.67", "1", "1.5", "2"]); ax.minorticks_off()
ax.set_xlabel("Experience-by-delegation interaction (odds ratio, log scale)")
ax.set_title("All four interactions lie within ±2-fold bounds")
top = len(ITEMS) - 0.32
ax.text(1.46, top, "1.5-fold", fontsize=7.5, color="#333333", va="top", ha="right")
ax.text(1.95, top, "2-fold", fontsize=7.5, color="#333333", va="top", ha="right")
ax.text(2.55, -0.85, "thick bar: 90% CI   thin bar: 95% CI   dot: estimate", fontsize=7.5, color="#333333",
        ha="right", va="center")
save(fig, "paper_fig6_rq2_equivalence.png")
