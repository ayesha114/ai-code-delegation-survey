"""
Build the analysis dataset from the Stack Overflow Developer Survey 2025 (public data).

Sample definition follows Assignment #2, Study 1/Study 2 population rules:
  * professional developers ("I am a developer by profession")
  * employed or independent contractor
  * use AI tools in development at least weekly (daily or weekly)
  * Junior = 1-2 years professional work experience; Senior = 5+ years;
    3-4 years (and <1 year) screened out.

Usage: python3 build_dataset.py <survey_results_public.csv> <output_dir>
"""
import sys
import numpy as np
import pandas as pd

src, out = sys.argv[1], sys.argv[2]
df = pd.read_csv(src, low_memory=False)
n_raw = len(df)

flow = [("All survey responses", n_raw)]
d = df[df.MainBranch == "I am a developer by profession"]
flow.append(("Developer by profession", len(d)))
d = d[d.Employment.isin(["Employed", "Independent contractor, freelancer, or self-employed"])]
flow.append(("Employed or independent contractor", len(d)))
d = d[d.AISelect.isin(["Yes, I use AI tools daily", "Yes, I use AI tools weekly"])]
flow.append(("Uses AI tools daily or weekly", len(d)))
d = d[d.WorkExp.notna()]
d = d[(d.WorkExp.between(1, 2)) | (d.WorkExp >= 5)].copy()
flow.append(("Junior (1-2 yrs) or Senior (5+ yrs) work experience", len(d)))
d = d[d.WorkExp <= 50].copy()
flow.append(("Plausible experience (<= 50 years)", len(d)))
d = d[d.AIFrustration.notna()].copy()
flow.append(("Answered the AI-frustration item (outcome available)", len(d)))

d["Experience_Group"] = np.where(d.WorkExp <= 2, "Junior", "Senior")

# --- Interaction-style proxy: how much of code writing is delegated to AI ---
def has(col, item):
    return d[col].fillna("").str.split(";").apply(lambda xs: item in [x.strip() for x in xs])

mostly = has("AIToolCurrently mostly AI", "Writing code")
partly = has("AIToolCurrently partially AI", "Writing code")
d["AI_Code_Writing_Delegation"] = np.select(
    [mostly, partly], ["High_Delegation", "Partial_Delegation"], default="Not_Currently_Using_AI_For_Writing_Code")

# --- Comprehension-cost indicators (binary, from multi-select AIFrustration) ---
items = {
    "Hard_To_Understand_AI_Code": "It’s hard to understand how or why the code works",
    "Debugging_AI_Code_Takes_Longer": "Debugging AI-generated code is more time-consuming",
    "AI_Solutions_Almost_Right": "AI solutions that are almost right, but not quite",
    "Less_Confident_Problem_Solving": "I’ve become less confident in my own problem-solving",
}
for k, v in items.items():
    d[k] = has("AIFrustration", v).astype(int)
d["Comprehension_Cost_Index_0_4"] = d[list(items)].sum(axis=1)
# Sensitivity version without "almost right" (the one item seniors endorse more)
d["Comprehension_Cost_Index3_0_3"] = d[["Hard_To_Understand_AI_Code", "Debugging_AI_Code_Takes_Longer",
                                        "Less_Confident_Problem_Solving"]].sum(axis=1)

# --- Trust, complexity, sentiment (ordinal) ---
d["Trust_In_AI_Accuracy_1_5"] = d.AIAcc.map({
    "Highly distrust": 1, "Somewhat distrust": 2, "Neither trust nor distrust": 3,
    "Somewhat trust": 4, "Highly trust": 5})
d["AI_Handles_Complex_Tasks_1_5"] = d.AIComplex.map({
    "Very poor at handling complex tasks": 1, "Bad at handling complex tasks": 2,
    "Neither good or bad at handling complex tasks": 3,
    "Good, but not great at handling complex tasks": 4, "Very well at handling complex tasks": 5})
d["AI_Sentiment_1_5"] = d.AISent.map({
    "Very unfavorable": 1, "Unfavorable": 2, "Indifferent": 3, "Favorable": 4, "Very favorable": 5})

# --- Perceived productivity (only respondents who use AI agents answered this block) ---
lik = {"AIAgentImpactStrongly disagree": 1, "AIAgentImpactSomewhat disagree": 2,
       "AIAgentImpactNeutral": 3, "AIAgentImpactSomewhat agree": 4, "AIAgentImpactStrongly agree": 5}
prod = pd.Series(np.nan, index=d.index)
for col, val in lik.items():
    hit = d[col].fillna("").str.contains("AI agents have increased my productivity.", regex=False)
    prod[hit] = val
d["Perceived_Productivity_Agents_1_5"] = prod

# --- Controls ---
d["AI_Use_Frequency"] = d.AISelect.map({"Yes, I use AI tools daily": "Daily", "Yes, I use AI tools weekly": "Weekly"})
d["Org_Size"] = d.OrgSize
d["Years_Professional_Experience"] = d.WorkExp
d["Years_Coding_Total"] = d.YearsCode
d["N_Languages_Used"] = d.LanguageHaveWorkedWith.fillna("").apply(lambda s: len([x for x in s.split(";") if x]))
d["Role"] = d.DevType
d["Education"] = d.EdLevel
d["IC_or_Manager"] = d.ICorPM
d["Country"] = d.Country
d["Vibe_Coding_Open_Text"] = d.AIExplain

keep = ["ResponseId", "Experience_Group", "Years_Professional_Experience", "Years_Coding_Total",
        "AI_Code_Writing_Delegation", "AI_Use_Frequency",
        *items, "Comprehension_Cost_Index_0_4", "Comprehension_Cost_Index3_0_3",
        "Trust_In_AI_Accuracy_1_5", "AI_Handles_Complex_Tasks_1_5", "AI_Sentiment_1_5",
        "Perceived_Productivity_Agents_1_5",
        "Org_Size", "Role", "Education", "IC_or_Manager", "Country", "N_Languages_Used", "Vibe_Coding_Open_Text"]
d = d[keep].rename(columns={"ResponseId": "SO_ResponseId"})
d.to_csv(f"{out}/AI_Comprehension_Global_Junior_Senior.csv", index=False)
# Appendix copy for the report: sequential IDs only, no SO ResponseId, no country, no free text
app = d.drop(columns=["SO_ResponseId", "Country", "Vibe_Coding_Open_Text", "Role", "Education", "IC_or_Manager"]).copy()
app.insert(0, "ID", [f"D{i+1:05d}" for i in range(len(app))])
app.to_csv(f"{out}/APPENDIX_Anonymized_Data.csv", index=False)

# Variable table with measurement scales (A.1)
vt = [
 ("Experience_Group", "Independent / moderator (A2 IV2)", "Junior = 1-2 yrs, Senior = 5+ yrs professional experience (WorkExp)", "Nominal (2 levels)"),
 ("Years_Professional_Experience", "Descriptive", "Self-reported years of professional work (WorkExp)", "Ratio"),
 ("AI_Code_Writing_Delegation", "Independent proxy (A2 IV1, interaction style)", "Writing code done mostly with AI (High) vs partially (Partial); third level 'Not currently' excluded from RQ3 models", "Nominal (3 levels)"),
 ("Hard_To_Understand_AI_Code", "Outcome item (A2 DV1 proxy)", "Selected 'hard to understand how or why the code works'", "Nominal (binary 0/1)"),
 ("Debugging_AI_Code_Takes_Longer", "Outcome item (A2 DV1/DV2 proxy)", "Selected 'debugging AI-generated code is more time-consuming'", "Nominal (binary 0/1)"),
 ("AI_Solutions_Almost_Right", "Outcome item (A2 DV1 proxy)", "Selected 'almost right, but not quite'", "Nominal (binary 0/1)"),
 ("Less_Confident_Problem_Solving", "Outcome item (A2 DV1 proxy)", "Selected 'less confident in my own problem-solving'", "Nominal (binary 0/1)"),
 ("Comprehension_Cost_Index_0_4", "Primary outcome (A2 DV1 proxy)", "Sum of the four binary items", "Ordinal / bounded count (0-4)"),
 ("Comprehension_Cost_Index3_0_3", "Sensitivity outcome", "Sum of three items, excluding 'almost right'", "Ordinal / bounded count (0-3)"),
 ("Trust_In_AI_Accuracy_1_5", "Secondary outcome", "AIAcc: 1 Highly distrust ... 5 Highly trust", "Ordinal (5-point)"),
 ("Perceived_Productivity_Agents_1_5", "Secondary outcome (A2 DV2 proxy)", "Agreement with 'AI agents have increased my productivity' (AI-agent users only)", "Ordinal (5-point)"),
 ("AI_Use_Frequency", "Control (A2 weekly AI use)", "Daily vs Weekly (AISelect)", "Ordinal (2 levels)"),
 ("Org_Size", "Control (A2 company size)", "Employer size categories (OrgSize)", "Ordinal"),
 ("N_Languages_Used", "Control (A2 language familiarity proxy)", "Count of languages used (LanguageHaveWorkedWith)", "Ratio (count)"),
]
pd.DataFrame(vt, columns=["Variable", "Role", "Operational definition", "Measurement scale"]).to_csv(
    f"{out}/variables_and_scales.csv", index=False)
pd.DataFrame(flow, columns=["Step", "N"]).to_csv(f"{out}/sample_flow.csv", index=False)
print(pd.DataFrame(flow, columns=["Step", "N"]).to_string(index=False))
print(d.Experience_Group.value_counts().to_string())
print(pd.crosstab(d.Experience_Group, d.AI_Code_Writing_Delegation).to_string())
