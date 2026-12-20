"""
Additional checks requested in review (2025 data).

  E1  Response-style control: do juniors simply select more options on the AI-frustration
      question? Compares juniors and seniors on the OTHER frustration options, and refits the
      RQ1 models with the number of other options selected as an extra control.
  E2  Experience as a continuous measure: all experience levels 0-50 years (including <1 and
      3-4 years), difficulty count by experience band, and models with log(1 + years).
  E3  RQ2 sensitivity: (a) the smallest interaction the design could detect with 80% power,
      by simulation from the observed group sizes and rates; (b) equivalence tests (TOST) of
      each interaction against odds-ratio bounds of 1.5 and 2.0; (c) delegation with three
      levels (none / partial / high) on the full analysis sample.
  E4  Respondents who skipped the AI-frustration question compared with those who answered.

Usage: python3 extra_analysis.py <survey_results_public.csv> <out_dir>
"""
import sys, json, re, warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
src, out = sys.argv[1], sys.argv[2]
SEED = 2026
raw = pd.read_csv(src, low_memory=False)

ITEMS = {
    "Hard_To_Understand_AI_Code": "It\u2019s hard to understand how or why the code works",
    "Debugging_AI_Code_Takes_Longer": "Debugging AI-generated code is more time-consuming",
    "AI_Solutions_Almost_Right": "AI solutions that are almost right, but not quite",
    "Less_Confident_Problem_Solving": "I\u2019ve become less confident in my own problem-solving",
}
ITEM_TEXTS = set(ITEMS.values())
IT = list(ITEMS)


def split(s):
    return [x.strip() for x in str(s).split(";") if x.strip()] if pd.notna(s) else []


def has(series, item):
    return series.apply(lambda s: item in split(s))


# ---------------- base filters (identical to build_dataset.py, before the experience filter) ----------------
b = raw[raw.MainBranch == "I am a developer by profession"]
b = b[b.Employment.isin(["Employed", "Independent contractor, freelancer, or self-employed"])]
b = b[b.AISelect.isin(["Yes, I use AI tools daily", "Yes, I use AI tools weekly"])]
b = b[b.WorkExp.notna() & (b.WorkExp >= 0) & (b.WorkExp <= 50)].copy()


# ---------------- controls (identical groupings to robust_analysis.py) ----------------
def role(s):
    s = str(s)
    if "full-stack" in s: return "Fullstack"
    if "back-end" in s: return "Backend"
    if "front-end" in s: return "Frontend"
    if any(k in s for k in ["Architect", "manager", "Manager", "Executive", "CTO"]): return "Architect_Manager"
    if any(k in s for k in ["mobile", "desktop", "embedded", "game"]): return "Mobile_Desktop_Embedded"
    if any(k in s for k in ["Data", "AI/ML", "data", "scientist"]): return "Data_AI"
    if any(k in s for k in ["DevOps", "Cloud", "System", "Security", "SRE", "Site Reliability"]): return "Ops_Infra"
    return "Other"


def org(s):
    m = {"Just me - I am a freelancer, sole proprietor, etc.": "1_Solo", "Less than 20 employees": "2_lt20",
         "20 to 99 employees": "3_20_99", "100 to 499 employees": "4_100_499", "500 to 999 employees": "5_500_999",
         "1,000 to 4,999 employees": "6_1k_5k", "5,000 to 9,999 employees": "7_5k_10k", "10,000 or more employees": "8_10k_plus"}
    return m.get(s, "9_Unknown")


def edu(s):
    s = str(s)
    if s.startswith("Master") or s.startswith("Professional"): return "3_Graduate"
    if s.startswith("Bachelor"): return "2_Bachelor"
    return "1_Below_bachelor"


def add_controls(d, top_c):
    d["role_g"] = d.DevType.apply(role)
    d["org_g"] = d.OrgSize.apply(org)
    d["edu_g"] = d.EdLevel.apply(edu)
    d["country_g"] = np.where(d.Country.isin(top_c), d.Country, "Other").astype(str)
    d["country_g"] = d.country_g.str.replace(r"[^A-Za-z]", "_", regex=True)
    d["daily"] = (d.AISelect == "Yes, I use AI tools daily").astype(int)
    d["n_lang"] = d.LanguageHaveWorkedWith.fillna("").apply(lambda s: len([x for x in s.split(";") if x])).clip(upper=20)
    return d


CTRL = "C(role_g) + C(org_g) + C(edu_g) + C(country_g) + daily + n_lang"


def code(d):
    for k, v in ITEMS.items():
        d[k] = has(d.AIFrustration, v).astype(int)
    d["count4"] = d[IT].sum(axis=1)
    mostly = has(d["AIToolCurrently mostly AI"], "Writing code")
    partly = has(d["AIToolCurrently partially AI"], "Writing code")
    d["deleg3"] = np.select([mostly, partly], ["2_High", "1_Partial"], default="0_None")
    return d


def or_row(fit, term, alpha=0.05):
    ci = fit.conf_int(alpha=alpha).loc[term]
    return {"OR": round(float(np.exp(fit.params[term])), 3),
            "CI": [round(float(np.exp(ci[0])), 3), round(float(np.exp(ci[1])), 3)],
            "p": float(fit.pvalues[term])}


R = {}

# =====================================================================================
# Main analysis sample (same as the paper: 1-2 or >=5 years, answered AIFrustration)
# =====================================================================================
m = b[(b.WorkExp.between(1, 2)) | (b.WorkExp >= 5)].copy()
m = m[m.AIFrustration.notna()].copy()
top_c = m.Country.value_counts().head(10).index
m = code(add_controls(m, top_c))
m["junior"] = (m.WorkExp <= 2).astype(int)
R["n_main"] = int(len(m))

# =====================================================================================
# E1 Response-style control
# =====================================================================================
opts = pd.Series([o for s in m.AIFrustration for o in split(s)]).value_counts()
# Options that are not complaints: "no problems" and "don't use AI regularly" answers
NONE_PAT = re.compile(r"^(none|n/a|i don.?t|i do not|no frustrations|i haven.?t encountered)", re.I)
other_opts = [o for o in opts.index if o not in ITEM_TEXTS and not NONE_PAT.search(o)]   # other complaints (write-in)
none_opts = [o for o in opts.index if NONE_PAT.search(o)]
m["n_other"] = m.AIFrustration.apply(lambda s: sum(o in other_opts for o in split(s)))
m["n_total"] = m.count4 + m.n_other
J, S = m[m.junior == 1], m[m.junior == 0]

opt_table = pd.DataFrame({
    "option": opts.index,
    "type": ["target item" if o in ITEM_TEXTS else ("not a complaint" if o in none_opts else "other complaint") for o in opts.index],
    "junior_pct": [round(100 * J.AIFrustration.apply(lambda s: o in split(s)).mean(), 1) for o in opts.index],
    "senior_pct": [round(100 * S.AIFrustration.apply(lambda s: o in split(s)).mean(), 1) for o in opts.index],
})
opt_table.to_csv(f"{out}/E1_frustration_options_by_group.csv", index=False)

u_other = stats.mannwhitneyu(J.n_other, S.n_other, alternative="two-sided")
e1 = {
    "n_other_options": len(other_opts), "other_options": other_opts, "none_type_options": none_opts,
    "mean_other_selected": {"junior": round(float(J.n_other.mean()), 3), "senior": round(float(S.n_other.mean()), 3)},
    "mean_total_selected": {"junior": round(float(J.n_total.mean()), 3), "senior": round(float(S.n_total.mean()), 3)},
    "other_mannwhitney_p": float(u_other.pvalue),
    "other_cliffs_delta": round(float(2 * u_other.statistic / (len(J) * len(S)) - 1), 3),
}
# RQ1 models with the number of other options as an extra control
e1["items_controlling_other"] = {}
for it in IT:
    f0 = smf.logit(f"{it} ~ junior + {CTRL}", data=m).fit(disp=0, maxiter=200)
    f1 = smf.logit(f"{it} ~ junior + n_other + {CTRL}", data=m).fit(disp=0, maxiter=200)
    e1["items_controlling_other"][it] = {"adjusted": or_row(f0, "junior"), "adjusted_plus_n_other": or_row(f1, "junior")}
ols0 = smf.ols(f"count4 ~ junior + {CTRL}", data=m).fit(cov_type="HC3")
ols1 = smf.ols(f"count4 ~ junior + n_other + {CTRL}", data=m).fit(cov_type="HC3")
e1["count_ols_junior_coef"] = {
    "adjusted": {"b": round(float(ols0.params["junior"]), 3), "CI": [round(float(x), 3) for x in ols0.conf_int().loc["junior"]], "p": float(ols0.pvalues["junior"])},
    "adjusted_plus_n_other": {"b": round(float(ols1.params["junior"]), 3), "CI": [round(float(x), 3) for x in ols1.conf_int().loc["junior"]], "p": float(ols1.pvalues["junior"])},
}
# Share of the four target items among all selected options (does the profile differ, not just the amount?)
sel = m[m.n_total > 0]
e1["target_share_of_selected"] = {"junior": round(float((sel.count4 / sel.n_total)[sel.junior == 1].mean()), 3),
                                  "senior": round(float((sel.count4 / sel.n_total)[sel.junior == 0].mean()), 3)}
R["E1_response_style"] = e1

# =====================================================================================
# E2 Experience as a continuous measure (all 0-50 years)
# =====================================================================================
c = b[b.AIFrustration.notna()].copy()
c = code(add_controls(c, top_c))
c["log_years"] = np.log1p(c.WorkExp)
bands = [(-0.1, 0.99, "<1"), (1, 2, "1-2"), (3, 4, "3-4"), (5, 9, "5-9"), (10, 19, "10-19"), (20, 50, "20+")]
c["band"] = pd.cut(c.WorkExp, bins=[-0.1, 0.99, 2, 4, 9, 19, 50], labels=[x[2] for x in bands])
band_tab = c.groupby("band", observed=True).agg(n=("count4", "size"), mean=("count4", "mean"), sd=("count4", "std"),
                                                 **{f"{it}_pct": (it, "mean") for it in IT}).reset_index()
band_tab["ci_low"] = band_tab["mean"] - 1.96 * band_tab["sd"] / np.sqrt(band_tab["n"])
band_tab["ci_high"] = band_tab["mean"] + 1.96 * band_tab["sd"] / np.sqrt(band_tab["n"])
for it in IT:
    band_tab[f"{it}_pct"] = (100 * band_tab[f"{it}_pct"]).round(1)
band_tab.round(3).to_csv(f"{out}/E2_count_by_experience_band.csv", index=False)

e2 = {"n": int(len(c)), "bands": band_tab.round(3).to_dict(orient="records")}
fc = smf.ols(f"count4 ~ log_years + {CTRL}", data=c).fit(cov_type="HC3")
e2["count_ols_log_years"] = {"b": round(float(fc.params["log_years"]), 3),
                             "CI": [round(float(x), 3) for x in fc.conf_int().loc["log_years"]], "p": float(fc.pvalues["log_years"])}
e2["count_spearman_years"] = {"rho": round(float(stats.spearmanr(c.WorkExp, c.count4).correlation), 3),
                              "p": float(stats.spearmanr(c.WorkExp, c.count4).pvalue)}
e2["items_log_years"] = {}
for it in IT:
    f = smf.logit(f"{it} ~ log_years + {CTRL}", data=c).fit(disp=0, maxiter=200)
    e2["items_log_years"][it] = or_row(f, "log_years")
R["E2_experience_continuous"] = e2

fig, ax = plt.subplots(figsize=(6.4, 3.6))
x = np.arange(len(band_tab))
ax.errorbar(x, band_tab["mean"], yerr=[band_tab["mean"] - band_tab["ci_low"], band_tab["ci_high"] - band_tab["mean"]],
            fmt="o-", color="#1f4e79", capsize=4)
ax.set_xlim(-0.4, len(band_tab) - 0.6)
ax.set_xticks(x, [f"{b}\nn = {n:,}" for b, n in zip(band_tab["band"].astype(str), band_tab["n"])])
ax.set_xlabel("Years of professional experience")
ax.set_ylabel("Mean reported-difficulty count (0-4)")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(f"{out}/fig6_experience_gradient.png", dpi=200)
plt.close(fig)

# =====================================================================================
# E3 RQ2 sensitivity
# =====================================================================================
mod = m[m.deleg3 != "0_None"].copy()
mod["high"] = (mod.deleg3 == "2_High").astype(int)
e3 = {"n_moderation": int(len(mod)),
      "cells": {f"{'junior' if j else 'senior'}_{'high' if h else 'partial'}": int(((mod.junior == j) & (mod.high == h)).sum())
                for j in (1, 0) for h in (1, 0)}}

# (a) minimum detectable interaction by simulation (saturated 2x2 model, Wald test, alpha .05)
rng = np.random.default_rng(SEED)
REPS = 4000
e3["mde"] = {}
for it in IT:
    rates = {k: mod[(mod.junior == j) & (mod.high == h)][it].mean() for k, j, h in
             [("js", 1, 0), ("jh", 1, 1), ("ss", 0, 0), ("sh", 0, 1)]}
    n = {k: int(((mod.junior == j) & (mod.high == h)).sum()) for k, j, h in
         [("js", 1, 0), ("jh", 1, 1), ("ss", 0, 0), ("sh", 0, 1)]}
    logit = lambda p: np.log(p / (1 - p))
    expit = lambda z: 1 / (1 + np.exp(-z))
    res = []
    for k_or in [1.25, 1.5, 1.75, 2.0, 2.5, 3.0]:
        for direction in (1, -1):
            lor = direction * np.log(k_or)
            p_jh = expit(logit(rates["js"]) + (logit(rates["sh"]) - logit(rates["ss"])) + lor)
            p = {"js": rates["js"], "jh": p_jh, "ss": rates["ss"], "sh": rates["sh"]}
            y = {kk: rng.binomial(n[kk], p[kk], size=REPS) + 0.5 for kk in p}
            nn = {kk: n[kk] + 1.0 for kk in p}
            est = (np.log(y["jh"] / (nn["jh"] - y["jh"])) - np.log(y["js"] / (nn["js"] - y["js"]))
                   - np.log(y["sh"] / (nn["sh"] - y["sh"])) + np.log(y["ss"] / (nn["ss"] - y["ss"])))
            se = np.sqrt(sum(1 / y[kk] + 1 / (nn[kk] - y[kk]) for kk in p))
            power = float(np.mean(np.abs(est / se) > 1.96))
            res.append({"interaction_OR": round(float(np.exp(lor)), 3), "power": round(power, 3)})
    up = [r for r in res if r["interaction_OR"] > 1 and r["power"] >= 0.8]
    dn = [r for r in res if r["interaction_OR"] < 1 and r["power"] >= 0.8]
    e3["mde"][it] = {"grid": res,
                     "smallest_OR_above_1_with_80pct_power": min([r["interaction_OR"] for r in up]) if up else "> 3.0",
                     "largest_OR_below_1_with_80pct_power": max([r["interaction_OR"] for r in dn]) if dn else "< 0.333"}

# (b) equivalence (TOST): 90% CI of the adjusted interaction OR inside [1/B, B]
e3["equivalence"] = {}
for it in IT:
    f = smf.logit(f"{it} ~ junior * high + {CTRL}", data=mod).fit(disp=0, maxiter=200)
    r90 = or_row(f, "junior:high", alpha=0.10)
    est, se = f.params["junior:high"], f.bse["junior:high"]
    out_b = {"OR": r90["OR"], "CI90": r90["CI"]}
    for B in (1.5, 2.0):
        p_low = 1 - stats.norm.cdf((est - np.log(1 / B)) / se)
        p_up = stats.norm.cdf((est - np.log(B)) / se)
        out_b[f"bound_{B}"] = {"p_TOST": round(float(max(p_low, p_up)), 4),
                               "equivalent": bool(r90["CI"][0] > 1 / B and r90["CI"][1] < B)}
    e3["equivalence"][it] = out_b

# (c) three-level delegation on the full analysis sample
e3["three_level"] = {"n": int(len(m)),
                     "cells": pd.crosstab(m.deleg3, m.junior.map({1: "junior", 0: "senior"})).to_dict()}
for it in IT:
    full = smf.logit(f"{it} ~ junior * C(deleg3) + {CTRL}", data=m).fit(disp=0, maxiter=200)
    red = smf.logit(f"{it} ~ junior + C(deleg3) + {CTRL}", data=m).fit(disp=0, maxiter=200)
    lr = 2 * (full.llf - red.llf)
    terms = [t for t in full.params.index if t.startswith("junior:")]
    e3["three_level"][it] = {"interactions": {t.replace("junior:C(deleg3)[T.", "").rstrip("]"): or_row(full, t) for t in terms},
                             "LR_test": {"chi2": round(float(lr), 3), "df": len(terms),
                                         "p": float(stats.chi2.sf(lr, len(terms)))}}
R["E3_rq2_sensitivity"] = e3

# =====================================================================================
# E4 Skipped vs answered the AI-frustration question (same experience bands as the paper)
# =====================================================================================
s = b[(b.WorkExp.between(1, 2)) | (b.WorkExp >= 5)].copy()
s = add_controls(s, top_c)
s["skipped"] = s.AIFrustration.isna().astype(int)
s["junior"] = (s.WorkExp <= 2).astype(int)
A, K = s[s.skipped == 0], s[s.skipped == 1]
e4 = {"n_answered": int(len(A)), "n_skipped": int(len(K)),
      "junior_pct": {"answered": round(100 * A.junior.mean(), 1), "skipped": round(100 * K.junior.mean(), 1)},
      "daily_pct": {"answered": round(100 * A.daily.mean(), 1), "skipped": round(100 * K.daily.mean(), 1)},
      "median_years": {"answered": float(A.WorkExp.median()), "skipped": float(K.WorkExp.median())}}
e4["junior_chi2_p"] = float(stats.chi2_contingency(pd.crosstab(s.skipped, s.junior))[1])
e4["daily_chi2_p"] = float(stats.chi2_contingency(pd.crosstab(s.skipped, s.daily))[1])
e4["years_mannwhitney_p"] = float(stats.mannwhitneyu(A.WorkExp, K.WorkExp).pvalue)
e4["role_pct"] = (pd.crosstab(s.role_g, s.skipped.map({0: "answered", 1: "skipped"}), normalize="columns") * 100).round(1).to_dict()
e4["role_chi2_p"] = float(stats.chi2_contingency(pd.crosstab(s.skipped, s.role_g))[1])
R["E4_skipped_vs_answered"] = e4

json.dump(R, open(f"{out}/extra_results.json", "w"), indent=2, default=str)
print("Additional checks written to", f"{out}/extra_results.json")
