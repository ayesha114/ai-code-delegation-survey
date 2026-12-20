"""
Robustness analysis (2025 data): does the junior-senior difference survive controls?

Models (all with controls for role, organisation size, education, country, AI-use frequency,
number of languages):
  R1  logistic regression per comprehension-cost item: item ~ junior + controls  (adjusted OR, Holm)
  R2  ordinal (proportional-odds) logistic regression on the 0-4 index and the 3-item index
  R3  proportional-odds check: binary logits at each cut-point of the index (ORs should be similar)
  R4  delegation x experience interaction with controls (RQ3)
  R5  inverse-probability weighting: junior vs senior groups balanced on the controls (weighted risk differences)
  R6  trust in AI accuracy: ordinal logit with controls (did the null result survive?)
Usage: python3 robust_analysis.py <dataset.csv> <out_dir>
"""
import sys, json, warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
src, out = sys.argv[1], sys.argv[2]
d = pd.read_csv(src)
ITEMS = ["Hard_To_Understand_AI_Code", "Debugging_AI_Code_Takes_Longer",
         "AI_Solutions_Almost_Right", "Less_Confident_Problem_Solving"]
LABEL = {"Hard_To_Understand_AI_Code": "Hard to understand AI code",
         "Debugging_AI_Code_Takes_Longer": "Debugging AI code takes longer",
         "AI_Solutions_Almost_Right": "AI solutions almost right",
         "Less_Confident_Problem_Solving": "Less confident in own problem-solving"}

# ---------------- control variables (grouped so every level has enough cases) ----------------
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
top_c = d.Country.value_counts().head(10).index
d["role_g"] = d.Role.apply(role)
d["org_g"] = d.Org_Size.apply(org)
d["edu_g"] = d.Education.apply(edu)
d["country_g"] = np.where(d.Country.isin(top_c), d.Country, "Other").astype(str)
d["country_g"] = d.country_g.str.replace(r"[^A-Za-z]", "_", regex=True)
d["junior"] = (d.Experience_Group == "Junior").astype(int)
d["daily"] = (d.AI_Use_Frequency == "Daily").astype(int)
d["n_lang"] = d.N_Languages_Used.clip(upper=20)
CTRL = "C(role_g) + C(org_g) + C(edu_g) + C(country_g) + daily + n_lang"
R = {"controls": "role (8 groups), organisation size (9 incl. unknown), education (3), country (top 10 + Other), daily AI use, number of languages (capped at 20)",
     "not_controlled_and_why": "Age: it largely measures experience itself (would absorb the effect of interest). People-manager status: almost only seniors (collinear); role grouping already contains managers.",
     "n": int(len(d)), "control_distribution_by_group": {}}
for c in ["role_g", "org_g", "edu_g"]:
    R["control_distribution_by_group"][c] = (pd.crosstab(d[c], d.Experience_Group, normalize="columns") * 100).round(1).to_dict()

def or_row(fit, term="junior"):
    ci = fit.conf_int().loc[term]
    return {"OR": round(float(np.exp(fit.params[term])), 3),
            "CI95": [round(float(np.exp(ci[0])), 3), round(float(np.exp(ci[1])), 3)], "p": float(fit.pvalues[term])}

# ---------------- R1 adjusted logistic per item ----------------
r1 = []
for it in ITEMS:
    crude = smf.logit(f"{it} ~ junior", data=d).fit(disp=0)
    adj = smf.logit(f"{it} ~ junior + {CTRL}", data=d).fit(disp=0, maxiter=200)
    r1.append({"item": it, "crude": or_row(crude), "adjusted": or_row(adj), "n": int(adj.nobs)})
ph = multipletests([x["adjusted"]["p"] for x in r1], method="holm")[1]
for x, p in zip(r1, ph): x["adjusted"]["p_holm"] = float(p)
R["R1_item_logistic"] = r1

# ---------------- R2 ordinal logit on index ----------------
def ordinal(dv):
    X = pd.get_dummies(d[["junior", "role_g", "org_g", "edu_g", "country_g", "daily", "n_lang"]],
                       columns=["role_g", "org_g", "edu_g", "country_g"], drop_first=True).astype(float)
    fit = OrderedModel(d[dv].astype(int), X, distr="logit").fit(method="bfgs", disp=0, maxiter=2000)
    b, se = fit.params["junior"], fit.bse["junior"]
    crude = OrderedModel(d[dv].astype(int), d[["junior"]].astype(float), distr="logit").fit(method="bfgs", disp=0)
    return {"adjusted_OR": round(float(np.exp(b)), 3), "CI95": [round(float(np.exp(b - 1.96 * se)), 3), round(float(np.exp(b + 1.96 * se)), 3)],
            "p": float(fit.pvalues["junior"]), "crude_OR": round(float(np.exp(crude.params["junior"])), 3), "n": int(fit.nobs)}
R["R2_ordinal_index4"] = ordinal("Comprehension_Cost_Index_0_4")
R["R2_ordinal_index3"] = ordinal("Comprehension_Cost_Index3_0_3")

# ---------------- R3 proportional-odds check ----------------
po = {}
for k in [1, 2, 3, 4]:
    d["_ge"] = (d.Comprehension_Cost_Index_0_4 >= k).astype(int)
    po[f"index>={k}"] = or_row(smf.logit(f"_ge ~ junior + {CTRL}", data=d).fit(disp=0, maxiter=200))
R["R3_proportional_odds_check"] = {"cutpoint_ORs": po,
    "reading": "Descriptive diagnostic only; differences in OR magnitude may indicate non-proportional odds. Primary conclusions rely on item-level and nonparametric analyses."}

# ---------------- R4 interaction with controls ----------------
m = d[d.AI_Code_Writing_Delegation.isin(["High_Delegation", "Partial_Delegation"])].copy()
m["high_deleg"] = (m.AI_Code_Writing_Delegation == "High_Delegation").astype(int)
r4 = {}
for it in ITEMS:
    fit = smf.logit(f"{it} ~ high_deleg * junior + {CTRL}", data=m).fit(disp=0, maxiter=200)
    r4[it] = {"interaction": or_row(fit, "high_deleg:junior"), "junior": or_row(fit), "high_deleg": or_row(fit, "high_deleg"), "n": int(fit.nobs)}
ols = smf.ols(f"Comprehension_Cost_Index_0_4 ~ high_deleg * junior + {CTRL}", data=m).fit(cov_type="HC3")
r4["index_OLS_HC3"] = {"interaction_b": round(float(ols.params["high_deleg:junior"]), 3), "p": float(ols.pvalues["high_deleg:junior"]), "n": int(ols.nobs)}
R["R4_interaction_with_controls"] = r4

# ---------------- R5 inverse-probability weighting (common support) ----------------
# Architect/manager roles are almost never held by juniors (positivity violation), so the weighted
# comparison is restricted to the roles both groups hold; propensity scores trimmed to [0.02, 0.98].
CTRL5 = CTRL
e = d[d.role_g != "Architect_Manager"].copy().reset_index(drop=True)
ps = smf.logit(f"junior ~ {CTRL5}", data=e).fit(disp=0, maxiter=200).predict(e)
keep = (ps > 0.02) & (ps < 0.98)
e, ps = e[keep].reset_index(drop=True), ps[keep].reset_index(drop=True)
pj = e.junior.mean()
e["_w"] = np.where(e.junior == 1, pj / ps, (1 - pj) / (1 - ps))      # stabilised ATE weights, no clipping
def wmean(x, ww): return float(np.sum(np.asarray(x) * np.asarray(ww)) / np.sum(ww))
dummies = pd.get_dummies(e[["role_g", "org_g", "edu_g", "country_g"]]).astype(float)
dummies["daily"] = e.daily; dummies["n_lang"] = e.n_lang
j, s_ = (e.junior == 1).values, (e.junior == 0).values
bal = {}
for c in dummies.columns:
    x = dummies[c].values; sd = np.sqrt((x[j].var() + x[s_].var()) / 2) or 1
    bal[c] = {"before": round((x[j].mean() - x[s_].mean()) / sd, 3),
              "after": round((wmean(x[j], e._w[j]) - wmean(x[s_], e._w[s_])) / sd, 3)}
max_before = max(abs(v["before"]) for v in bal.values()); max_after = max(abs(v["after"]) for v in bal.values())
r5 = {"sample": "excludes architect/manager roles (1.2% of juniors vs 12.8% of seniors: no overlap to weight on); propensity trimmed to [0.02, 0.98]",
      "n": int(len(e)), "n_junior": int(j.sum()), "n_senior": int(s_.sum()),
      "max_abs_SMD_before": round(max_before, 3), "max_abs_SMD_after": round(max_after, 3),
      "balance_rule": "|SMD| < 0.1 after weighting = balanced", "items": {}}
rng = np.random.default_rng(2026)
for it in ITEMS:
    rd = wmean(e[it][j], e._w[j]) - wmean(e[it][s_], e._w[s_])
    boots = []
    for _ in range(500):
        idx = rng.integers(0, len(e), len(e)); b = e.iloc[idx]; bj = (b.junior == 1).values; bs = ~bj
        boots.append(wmean(b[it].values[bj], b._w.values[bj]) - wmean(b[it].values[bs], b._w.values[bs]))
    r5["items"][it] = {"weighted_pct_junior": round(100 * wmean(e[it][j], e._w[j]), 1),
                       "weighted_pct_senior": round(100 * wmean(e[it][s_], e._w[s_]), 1),
                       "risk_difference_pp": round(100 * rd, 1),
                       "CI95_pp": [round(float(100 * np.percentile(boots, 2.5)), 1), round(float(100 * np.percentile(boots, 97.5)), 1)]}
R["R5_IPW"] = r5

# ---------------- R6 trust with controls ----------------
t = d.dropna(subset=["Trust_In_AI_Accuracy_1_5"]).copy()
X = pd.get_dummies(t[["junior", "role_g", "org_g", "edu_g", "country_g", "daily", "n_lang"]],
                   columns=["role_g", "org_g", "edu_g", "country_g"], drop_first=True).astype(float)
ft = OrderedModel(t.Trust_In_AI_Accuracy_1_5.astype(int), X, distr="logit").fit(method="bfgs", disp=0, maxiter=2000)
b, se = ft.params["junior"], ft.bse["junior"]
R["R6_trust_ordinal_adjusted"] = {"OR": round(float(np.exp(b)), 3), "CI95": [round(float(np.exp(b - 1.96 * se)), 3), round(float(np.exp(b + 1.96 * se)), 3)],
                                  "p": float(ft.pvalues["junior"]), "n": int(ft.nobs)}

json.dump(R, open(f"{out}/robustness_results.json", "w"), indent=2, default=float)

# ---------------- Figure 5: forest plot crude vs adjusted ----------------
fig, ax = plt.subplots(figsize=(8.6, 4.2))
order = sorted(r1, key=lambda x: x["adjusted"]["OR"])
for i, x in enumerate(order):
    for off, key, col, lab in [(0.15, "crude", "#9AA5B1", "Crude"), (-0.15, "adjusted", "#2F6690", "Adjusted for controls")]:
        o = x[key]
        ax.plot(o["CI95"], [i + off, i + off], color=col, lw=2)
        ax.plot(o["OR"], i + off, "o", color=col, ms=6, label=lab if i == 0 else None)
        if o["OR"] < 1:
            ax.text(o["CI95"][0] / 1.04, i + off, f"{o['OR']:.2f}", va="center", ha="right", fontsize=8.5, color=col)
        else:
            ax.text(o["CI95"][1] * 1.04, i + off, f"{o['OR']:.2f}", va="center", fontsize=8.5, color=col)
ax.axvline(1, color="#555", lw=1, ls="--")
ax.set_xscale("log"); ax.set_xlim(0.45, 3.6)
from matplotlib.ticker import NullFormatter, FixedLocator
ax.xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 3])); ax.set_xticklabels(["0.5", "1", "2", "3"]); ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_yticks(range(len(order))); ax.set_yticklabels([LABEL[x["item"]] for x in order])
ax.set_xlabel("Odds ratio, junior vs senior (log scale; >1 = juniors report it more)")
# Paper Figure 2 (no title in the image; the caption is in the paper)
ax.legend(frameon=False, loc="lower right", fontsize=8.5); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(f"{out}/fig5_forest_adjusted_OR.png", dpi=200); plt.close(fig)

# console summary
print("R1 adjusted ORs:"); [print(f"  {x['item']}: crude {x['crude']['OR']} -> adjusted {x['adjusted']['OR']} {x['adjusted']['CI95']} p_holm={x['adjusted']['p_holm']:.2g}") for x in r1]
print("R2 ordinal 4-item:", R["R2_ordinal_index4"]); print("R2 ordinal 3-item:", R["R2_ordinal_index3"])
print("R3 PO check:", {k: v["OR"] for k, v in po.items()})
print("R4 interactions:", {k: (v["interaction"] if "interaction" in v else v) for k, v in r4.items()})
print("R5 IPW (common support) n=",r5["n"],"balance:", max_before, "->", max_after); [print("  ", k, v) for k, v in r5["items"].items()]
print("R6 trust:", R["R6_trust_ordinal_adjusted"])
