"""
Draw the Part B qualitative corpus: open-text answers to the SO 2025 question
"In your own words, is vibe coding part of your professional development work?"
from the same analysis sample. Stratified 20 junior + 20 senior, substantive answers only (>= 15 words),
fixed seed for reproducibility. URLs/e-mails are masked.
Usage: python3 qual_sample.py <dataset.csv> <output.xlsx>
"""
import re, sys
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill
from openpyxl.utils import get_column_letter

src, out = sys.argv[1], sys.argv[2]
d = pd.read_csv(src)
t = d.dropna(subset=["Vibe_Coding_Open_Text"]).copy()
t["text"] = (t.Vibe_Coding_Open_Text.str.replace(r"https?://\S+|www\.\S+", "[URL]", regex=True)
             .str.replace(r"\S+@\S+\.\S+", "[EMAIL]", regex=True).str.strip())
t["words"] = t.text.str.split().str.len()
pool = t[t.words >= 15]
print("Eligible substantive answers:", pool.groupby("Experience_Group").size().to_dict())
s = pd.concat([pool[pool.Experience_Group == g].sample(20, random_state=2026) for g in ["Junior", "Senior"]])
s = s.sample(frac=1, random_state=7).reset_index(drop=True)          # shuffle so coders are blind-ish to order
s.insert(0, "Response_Code", [f"R{i+1:02d}" for i in range(len(s))])
s["Agreement_Subset_20pct"] = ["Yes" if i < 10 else "No" for i in range(len(s))]  # 10/40 = 25%

# Optional supplementary PURPOSIVE corpus: answers that mention understanding/review/skills,
# because the AIExplain question is about vibe coding, not comprehension. Selection is keyword-based
# (documented below) and must be reported as purposive (it over-represents comprehension talk by design).
KW = r"understand|comprehen|review|read (?:the|every|each)|debug|learn|skill|knowledge|blind|trust|verify|check|maintain|explain"
rest = pool[~pool.text.isin(s.text)]
purp_pool = rest[rest.text.str.contains(KW, case=False, regex=True)]
print("Eligible purposive answers:", purp_pool.groupby("Experience_Group").size().to_dict())
p = pd.concat([purp_pool[purp_pool.Experience_Group == g].sample(20, random_state=2027) for g in ["Junior", "Senior"]])
p = p.sample(frac=1, random_state=8).reset_index(drop=True)
p.insert(0, "Response_Code", [f"P{i+1:02d}" for i in range(len(p))])
p["Agreement_Subset_20pct"] = ["Yes" if i < 10 else "No" for i in range(len(p))]

wb = Workbook()
hdr = Font(bold=True, color="FFFFFF"); fill = PatternFill("solid", fgColor="2F6690")
def sheet(ws, cols, rows, widths):
    ws.append(cols)
    for c in ws[1]: c.font = hdr; c.fill = fill; c.alignment = Alignment(wrap_text=True, vertical="top")
    for r in rows: ws.append(r)
    for i, w in enumerate(widths, 1): ws.column_dimensions[get_column_letter(i)].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row: c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"

ws = wb.active; ws.title = "Corpus"
sheet(ws, ["Response_Code", "Experience_Group", "Years_Prof_Exp", "AI_Code_Writing_Delegation", "Agreement_Subset_20pct",
           "Response_Text", "Coder_A_Codes (Ayesha)", "Coder_B_Codes (Arooj)", "Final_Agreed_Codes", "Memo"],
      [[r.Response_Code, r.Experience_Group, r.Years_Professional_Experience, r.AI_Code_Writing_Delegation,
        r.Agreement_Subset_20pct, r.text, "", "", "", ""] for r in s.itertuples()],
      [10, 11, 9, 20, 11, 80, 28, 28, 28, 25])
sheet(wb.create_sheet("Corpus_Purposive_Optional"),
      ["Response_Code", "Experience_Group", "Years_Prof_Exp", "AI_Code_Writing_Delegation", "Agreement_Subset_20pct",
       "Response_Text", "Coder_A_Codes (Ayesha)", "Coder_B_Codes (Arooj)", "Final_Agreed_Codes", "Memo"],
      [[r.Response_Code, r.Experience_Group, r.Years_Professional_Experience, r.AI_Code_Writing_Delegation,
        r.Agreement_Subset_20pct, r.text, "", "", "", ""] for r in p.itertuples()],
      [10, 11, 9, 20, 11, 80, 28, 28, 28, 25])
sheet(wb.create_sheet("Codebook"), ["Code_Name", "Definition", "Include_When", "Exclude_When", "Example_Quote (Response_Code)", "Theme"],
      [], [22, 40, 30, 30, 50, 22])
sheet(wb.create_sheet("Theme_Map"), ["Theme", "Codes_In_Theme", "N_Sources_Junior", "N_Sources_Senior", "N_Sources_Total", "How_Theme_Was_Formed"],
      [], [24, 40, 12, 12, 12, 50])
sheet(wb.create_sheet("Agreement"), ["Response_Code", "Coder_A_Codes", "Coder_B_Codes", "Agree (Y/N/Partial)", "Disagreement_Resolution"],
      [[r.Response_Code, "", "", "", ""] for r in s[s.Agreement_Subset_20pct == "Yes"].itertuples()], [12, 35, 35, 14, 50])
src_ws = wb.create_sheet("Source")
for line in ["Source: Stack Overflow Annual Developer Survey 2025, public dataset (survey_results_public.csv), question AIExplain.",
             "Sample: same filtered analysis sample as Part A (professional, employed developers using AI daily/weekly; Junior 1-2 yrs, Senior 5+ yrs).",
             "Selection: answers with >= 15 words; random sample of 20 Junior + 20 Senior (pandas random_state=2026), then shuffled (random_state=7).",
             f"Eligible pool: {pool.groupby('Experience_Group').size().to_dict()}",
             "Anonymization: survey is anonymous; URLs and e-mail addresses masked as [URL]/[EMAIL]. SO ResponseIds are not shown in this corpus.",
             "Procedure: Coder A and Coder B open-code ALL 40 independently, without seeing each other's codes; Agreement sheet covers R01-R10 (25%).",
             "How to enter codes: write code names separated by ';' (e.g. 'prototype_only; distrust_quality'). Use the exact same spelling as the Codebook sheet.",
             "Codebook sheet: Code_Name must match the codes used; Theme column maps each code to a theme (used for the theme-map counts).",
             "",
             "OPTIONAL sheet Corpus_Purposive_Optional (P01-P40): a second, PURPOSIVE sample, because the AIExplain question asks about vibe coding, not comprehension.",
             f"  Selection: answers (>= 15 words, not already in the random corpus) matching the keyword pattern: {KW}",
             f"  Eligible pool: {purp_pool.groupby('Experience_Group').size().to_dict()}; random 20 Junior + 20 Senior (random_state=2027), shuffled (random_state=8).",
             "  Report it as purposive: it deliberately over-represents comprehension-related talk, so theme frequencies from it are NOT representative.",
             "  Use the random corpus (R01-R40) as the main corpus; the purposive sheet can deepen themes about understanding/review/skills."]:
    src_ws.append([line])
src_ws.column_dimensions["A"].width = 150
wb.save(out)
print(s[["Response_Code", "Experience_Group", "words"]].groupby("Experience_Group").words.describe())
