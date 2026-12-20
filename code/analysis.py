"""
Part A quantitative analysis: Junior vs Senior professional developers (global), SO Survey 2025.
Usage: python3 analysis.py <dataset.csv> <output_dir>
"""
import sys, json
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, out = sys.argv[1], sys.argv[2]
d = pd.read_csv(src)
R = {}
ALPHA = 0.05
J, S = "Junior", "Senior"
COL = {J: "#D9822B", S: "#2F6690"}
ITEMS = ["Hard_To_Understand_AI_Code", "Debugging_AI_Code_Takes_Longer",
         "AI_Solutions_Almost_Right", "Less_Confident_Problem_Solving"]
LABEL = {"Hard_To_Understand_AI_Code": "Hard to understand\nhow/why AI code works",
         "Debugging_AI_Code_Takes_Longer": "Debugging AI code\ntakes longer",
         "AI_Solutions_Almost_Right": "AI solutions almost\nright, not quite",
         "Less_Confident_Problem_Solving": "Less confident in own\nproblem-solving"}

def cliffs_delta(x, y):
    u = stats.mannwhitneyu(x, y, alternative="two-sided").statistic
    return 2 * u / (len(x) * len(y)) - 1

def cliff_mag(v):
    a = abs(v)
    return "negligible" if a < .147 else "small" if a < .33 else "medium" if a < .474 else "large"

def cohens_d(x, y):
    nx, ny = len(x), len(y)
    sp = np.sqrt(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (nx + ny - 2))
    return (x.mean() - y.mean()) / sp

# ---------------- A.1 Descriptives ----------------
desc = {}
for v in ["Comprehension_Cost_Index_0_4", "Trust_In_AI_Accuracy_1_5", "Years_Professional_Experience",
          "Perceived_Productivity_Agents_1_5"]:
    g = d.groupby("Experience_Group")[v].agg(["count", "mean", "median", "std", "min", "max"]).round(3)
    desc[v] = g.reset_index().to_dict("records")
freq = d.groupby("Experience_Group")[ITEMS].mean().mul(100).round(1)
desc["indicator_percent"] = freq.reset_index().to_dict("records")
desc["delegation_counts"] = pd.crosstab(d.Experience_Group, d.AI_Code_Writing_Delegation).reset_index().to_dict("records")
desc["ai_frequency_counts"] = pd.crosstab(d.Experience_Group, d.AI_Use_Frequency).reset_index().to_dict("records")
R["descriptives"] = desc

# Figure 1: indicator percentages
fig, ax = plt.subplots(figsize=(9, 4.8))
x = np.arange(len(ITEMS)); w = 0.38
for i, g in enumerate([J, S]):
    vals = freq.loc[g, ITEMS].values
    bars = ax.bar(x + (i - .5) * w, vals, w, label=f"{g} (n={int((d.Experience_Group==g).sum()):,})", color=COL[g])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + .8, f"{v:.1f}%", ha="center", fontsize=8.5)
ax.set_xticks(x); ax.set_xticklabels([LABEL[i] for i in ITEMS], fontsize=9)
ax.set_ylabel("% of developers reporting the problem"); ax.set_ylim(0, max(freq.values.max() + 10, 10))
# Paper Figure 1 (no title in the image; the caption is in the paper)
ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(f"{out}/fig1_indicators_by_experience.png", dpi=200); plt.close(fig)

# Figure 2: distribution of index (bar of proportions per score) + box plot
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for i, g in enumerate([J, S]):
    p = d[d.Experience_Group == g].Comprehension_Cost_Index_0_4.value_counts(normalize=True).sort_index().reindex(range(5), fill_value=0) * 100
    axes[0].bar(np.arange(5) + (i - .5) * .38, p.values, .38, color=COL[g], label=g)
axes[0].set_xlabel("Comprehension-cost index (0-4)"); axes[0].set_ylabel("% of group")
axes[0].set_title("Distribution of index", fontsize=10); axes[0].legend(frameon=False)
bp = axes[1].boxplot([d[d.Experience_Group == g].Comprehension_Cost_Index_0_4 for g in [J, S]],
                     tick_labels=[J, S], patch_artist=True, showmeans=True, widths=.5)
for patch, g in zip(bp["boxes"], [J, S]): patch.set_facecolor(COL[g]); patch.set_alpha(.6)
axes[1].set_ylabel("Reported-difficulty count (0-4)"); axes[1].set_title("Box plot (triangle = mean)", fontsize=10)
for a in axes: a.spines[["top", "right"]].set_visible(False)
fig.suptitle("Supplementary: reported-difficulty count (0-4) by experience group", fontsize=10.5)
fig.tight_layout(); fig.savefig(f"{out}/fig2_index_distribution_boxplot.png", dpi=200); plt.close(fig)

# ---------------- A.2 Assumption checks ----------------
xj = d[d.Experience_Group == J].Comprehension_Cost_Index_0_4.astype(float)
xs = d[d.Experience_Group == S].Comprehension_Cost_Index_0_4.astype(float)
rng = np.random.default_rng(2026)
sw = {}
for g, x in [(J, xj), (S, xs)]:
    # Shapiro-Wilk is unreliable above n=5000; test a fixed random subsample of 1,000 and the full group with D'Agostino K^2
    sub = rng.choice(x.values, size=min(1000, len(x)), replace=False)
    w_, p_ = stats.shapiro(sub)
    k2, pk = stats.normaltest(x)
    sw[g] = {"shapiro_W_subsample_1000": round(w_, 4), "shapiro_p": float(p_),
             "dagostino_K2_full": round(k2, 2), "dagostino_p": float(pk),
             "skew": round(stats.skew(x), 3), "kurtosis": round(stats.kurtosis(x), 3)}
lev = stats.levene(xj, xs, center="median")
R["assumptions"] = {"normality": sw, "levene_brown_forsythe": {"W": round(lev.statistic, 3), "p": float(lev.pvalue)}}

fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for a, (g, x) in zip(axes, [(J, xj), (S, xs)]):
    stats.probplot(x + rng.uniform(-.15, .15, len(x)), dist="norm", plot=a)
    a.set_title(f"Q-Q plot: {g} (jittered)", fontsize=10)
    a.get_lines()[0].set_markersize(2); a.get_lines()[0].set_alpha(.4)
fig.suptitle("Supplementary: normality check of the reported-difficulty count", fontsize=10.5)
fig.tight_layout(); fig.savefig(f"{out}/fig3_qq_plots.png", dpi=200); plt.close(fig)

# ---------------- A.3 Tests and effect sizes ----------------
mw = stats.mannwhitneyu(xj, xs, alternative="two-sided")
n1, n2 = len(xj), len(xs)
z = (mw.statistic - n1 * n2 / 2) / np.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)
cd = cliffs_delta(xj, xs)
# bootstrap CI for Cliff's delta (stratified)
boots = []
for _ in range(1000):
    bj = rng.choice(xj.values, n1); bs = rng.choice(xs.values, n2)
    boots.append(cliffs_delta(bj, bs))
wt = stats.ttest_ind(xj, xs, equal_var=False)
R["primary_test_H1"] = {
    "A2_hypothesis_tested": ("Experience-group main effect on comprehension from Study 1 (RQ3), DV1 measured by the "
                             "self-reported comprehension-cost proxy. H1 is the precondition for H1_1: "
                             "juniors bear a larger comprehension cost. The H0_1 interaction itself is tested in rq3_moderation."),
    "H0": "Comprehension-cost index distributions do not differ between junior and senior developers",
    "H1": "The distributions differ (two-sided); juniors expected to report higher cost",
    "alpha": ALPHA,
    "test": "Mann-Whitney U (two-sided)", "U": float(mw.statistic), "z": round(z, 3), "p": float(mw.pvalue),
    "r_effect": round(abs(z) / np.sqrt(n1 + n2), 3),
    "cliffs_delta": round(cd, 3), "cliffs_delta_95CI": [round(np.percentile(boots, 2.5), 3), round(np.percentile(boots, 97.5), 3)],
    "cliffs_magnitude": cliff_mag(cd), "n_junior": n1, "n_senior": n2,
    "decision": "reject H0" if mw.pvalue < ALPHA else "do not reject H0",
    "sensitivity_welch_t": {"t": round(wt.statistic, 3), "p": float(wt.pvalue), "df": round(float(wt.df), 1),
                            "cohens_d": round(cohens_d(xj, xs), 3)}}

# Item-level chi-square with odds ratios and Holm correction
rows = []
for it in ITEMS:
    tab = pd.crosstab(d.Experience_Group, d[it]).reindex(index=[J, S], columns=[0, 1])
    chi2, p, dof, exp = stats.chi2_contingency(tab, correction=False)
    a, b = tab.loc[J, 1], tab.loc[J, 0]; c, e = tab.loc[S, 1], tab.loc[S, 0]
    OR = (a * e) / (b * c); se = np.sqrt(1/a + 1/b + 1/c + 1/e)
    rows.append({"indicator": it, "junior_pct": round(100 * a / (a + b), 1), "senior_pct": round(100 * c / (c + e), 1),
                 "chi2": round(chi2, 2), "df": dof, "p": p, "cramers_v": round(np.sqrt(chi2 / tab.values.sum()), 3),
                 "odds_ratio_junior_vs_senior": round(OR, 2),
                 "OR_95CI": [round(np.exp(np.log(OR) - 1.96 * se), 2), round(np.exp(np.log(OR) + 1.96 * se), 2)]})
ph = multipletests([r["p"] for r in rows], method="holm")[1]
for r, p in zip(rows, ph): r["p_holm"] = p; r["decision"] = "reject H0" if p < ALPHA else "do not reject H0"
R["item_tests"] = rows

# Sensitivity: 3-item index without "almost right" (the item that runs in the opposite direction)
x3j = d[d.Experience_Group == J].Comprehension_Cost_Index3_0_3; x3s = d[d.Experience_Group == S].Comprehension_Cost_Index3_0_3
m3 = stats.mannwhitneyu(x3j, x3s, alternative="two-sided")
z3 = (m3.statistic - n1 * n2 / 2) / np.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)
c3 = cliffs_delta(x3j, x3s)
R["sensitivity_3item_index"] = {
    "reason": "'AI solutions almost right' is endorsed more by seniors and pulls against the other three items",
    "test": "Mann-Whitney U (two-sided)", "alpha": ALPHA, "U": float(m3.statistic), "z": round(z3, 3), "p": float(m3.pvalue),
    "mean_junior": round(x3j.mean(), 3), "mean_senior": round(x3s.mean(), 3),
    "median_junior": float(x3j.median()), "median_senior": float(x3s.median()),
    "cliffs_delta": round(c3, 3), "cliffs_magnitude": cliff_mag(c3),
    "decision": "reject H0" if m3.pvalue < ALPHA else "do not reject H0"}
# Item intercorrelations (phi) to document the construct issue
R["item_phi_correlations"] = d[ITEMS].corr().round(3).to_dict()

# Trust (secondary, ordinal)
tj = d[d.Experience_Group == J].Trust_In_AI_Accuracy_1_5.dropna(); ts = d[d.Experience_Group == S].Trust_In_AI_Accuracy_1_5.dropna()
mt = stats.mannwhitneyu(tj, ts, alternative="two-sided")
R["trust_test"] = {"test": "Mann-Whitney U", "U": float(mt.statistic), "p": float(mt.pvalue),
                   "median_junior": float(tj.median()), "median_senior": float(ts.median()),
                   "mean_junior": round(tj.mean(), 3), "mean_senior": round(ts.mean(), 3),
                   "cliffs_delta": round(cliffs_delta(tj, ts), 3), "n_junior": len(tj), "n_senior": len(ts)}

# ---------------- RQ3: moderation (style proxy x experience) ----------------
m = d[d.AI_Code_Writing_Delegation.isin(["High_Delegation", "Partial_Delegation"])].copy()
m["junior"] = (m.Experience_Group == J).astype(int)
m["high_deleg"] = (m.AI_Code_Writing_Delegation == "High_Delegation").astype(int)
m["daily"] = (m.AI_Use_Frequency == "Daily").astype(int)
cell = m.groupby(["Experience_Group", "AI_Code_Writing_Delegation"]).agg(
    n=("junior", "size"), hard_pct=("Hard_To_Understand_AI_Code", lambda s: round(100 * s.mean(), 1)),
    debug_pct=("Debugging_AI_Code_Takes_Longer", lambda s: round(100 * s.mean(), 1)),
    index_mean=("Comprehension_Cost_Index_0_4", lambda s: round(s.mean(), 3))).reset_index()
R["rq3_cells"] = cell.to_dict("records")
R["rq3_sample_note"] = {
    "n_in_models": int(len(m)),
    "excluded_not_using_ai_for_writing_code": int((d.AI_Code_Writing_Delegation == "Not_Currently_Using_AI_For_Writing_Code").sum()),
    "excluded_by_group": d[d.AI_Code_Writing_Delegation == "Not_Currently_Using_AI_For_Writing_Code"].Experience_Group.value_counts().to_dict(),
    "reason": "The delegation proxy only defines interaction style for developers who use AI to write code; "
              "the third level has no style to compare, so it is excluded from RQ3 models.",
    "alpha": ALPHA}
rq3 = {}
for dv in ["Hard_To_Understand_AI_Code", "Debugging_AI_Code_Takes_Longer"]:
    fit = smf.logit(f"{dv} ~ high_deleg * junior + daily", data=m).fit(disp=0)
    ci = fit.conf_int()
    rq3[dv] = {k: {"OR": round(float(np.exp(fit.params[k])), 3),
                   "OR_95CI": [round(float(np.exp(ci.loc[k, 0])), 3), round(float(np.exp(ci.loc[k, 1])), 3)],
                   "p": float(fit.pvalues[k])} for k in fit.params.index}
    rq3[dv]["n"] = int(fit.nobs)
ols = smf.ols("Comprehension_Cost_Index_0_4 ~ high_deleg * junior + daily", data=m).fit(cov_type="HC3")
rq3["Comprehension_Cost_Index_OLS_HC3"] = {k: {"b": round(float(ols.params[k]), 3), "p": float(ols.pvalues[k])} for k in ols.params.index}
rq3["Comprehension_Cost_Index_OLS_HC3"]["n"] = int(ols.nobs)
R["rq3_moderation"] = rq3

fig, ax = plt.subplots(figsize=(6.4, 4.4))
for g in [J, S]:
    sub = cell[cell.Experience_Group == g].set_index("AI_Code_Writing_Delegation").loc[["Partial_Delegation", "High_Delegation"]]
    ax.plot(["Partial delegation", "High delegation"], sub.hard_pct, marker="o", color=COL[g], lw=2, label=g)
    for xx, (yy, nn) in enumerate(zip(sub.hard_pct, sub.n)):
        ax.annotate(f"{yy}% (n={nn})", (xx, yy), textcoords="offset points", xytext=(8, 4), fontsize=8.5, color=COL[g])
ax.set_ylabel("% reporting AI code is hard to understand")
ax.set_xlabel("How much code writing is delegated to AI")
# Paper Figure 3 (no title in the image; the caption is in the paper)
ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False); ax.set_xlim(-.3, 1.6)
fig.tight_layout(); fig.savefig(f"{out}/fig4_interaction_plot.png", dpi=200); plt.close(fig)

# ---------------- Productivity side (H2 proxy) ----------------
pp = m.dropna(subset=["Perceived_Productivity_Agents_1_5"])
ph_ = pp[pp.high_deleg == 1].Perceived_Productivity_Agents_1_5; pl_ = pp[pp.high_deleg == 0].Perceived_Productivity_Agents_1_5
mp = stats.mannwhitneyu(ph_, pl_, alternative="two-sided")
R["productivity_test"] = {"A2_hypothesis_tested": "H0_2/H1_2 (style -> productivity), with perceived productivity as proxy",
                          "subset_note": "Only respondents who use AI agents answered the productivity item",
                          "n_total": int(len(pp)), "alpha": ALPHA,
                          "H0": "Perceived productivity does not differ between high and partial delegation",
                          "test": "Mann-Whitney U", "U": float(mp.statistic), "p": float(mp.pvalue),
                          "n_high": len(ph_), "n_partial": len(pl_),
                          "mean_high": round(ph_.mean(), 3), "mean_partial": round(pl_.mean(), 3),
                          "median_high": float(ph_.median()), "median_partial": float(pl_.median()),
                          "cliffs_delta": round(cliffs_delta(ph_, pl_), 3)}

json.dump(R, open(f"{out}/results.json", "w"), indent=2, default=float)
print(json.dumps(R, indent=1, default=float))
