"""
Coder A (AI-assisted coder: Claude) - inductive open coding of the random corpus R01-R40.
Produces: filled workbook (Coder A column, codebook, theme map), a BLIND sheet for the human Coder B,
and theme counts computed from the codes below.
Usage: python3 coding_coderA.py <template.xlsx> <out_dir>
"""
import sys
import pandas as pd
from openpyxl import load_workbook, Workbook
from openpyxl.styles import Font, Alignment, PatternFill
from openpyxl.utils import get_column_letter

src, out = sys.argv[1], sys.argv[2]

# ---------------- Codebook (developed inductively from R01-R40) ----------------
CODEBOOK = [
 # code, theme, definition, include, exclude, example (code)
 ("bounded_low_risk_use", "T1 Bounded delegation",
  "AI/vibe coding is confined to small, well-specified, low-stakes or throwaway work.",
  "Mentions scripts, snippets, boilerplate, prototypes, 'things that don't matter', specific/targeted tasks.",
  "General statements of use without any limit on scope (use stance code only).", "R05"),
 ("starting_point_ideation", "T1 Bounded delegation",
  "AI output is used to start, scaffold or brainstorm, not as the finished product.",
  "Init a project, starting point, inspiration, brainstorming, novel ideas, 'good start'.",
  "Use for finishing/fixing existing code (use bounded_low_risk_use).", "R11"),
 ("complexity_ceiling", "T1 Bounded delegation",
  "AI is seen as failing on complex, large, legacy or architecture-level work.",
  "Complex tasks, large amounts of code, hard parts, legacy codebases, architect level.",
  "Generic distrust of quality without reference to task size/complexity (use quality_distrust).", "R28"),
 ("unfamiliar_territory", "T1 Bounded delegation",
  "AI is used specifically where the developer lacks familiarity (language/framework).",
  "Unfamiliar frameworks or languages named as the use context.",
  "Learning in general without a usage context.", "R27"),
 ("understanding_as_precondition", "T2 Understanding as the price of using AI",
  "The developer must understand the code (or project) to rely on, maintain or own it.",
  "Explicit link between understanding and relying/maintaining/owning code.",
  "Understanding of the *goal* to steer AI (use expertise_steers_ai).", "R09"),
 ("review_and_validate", "T2 Understanding as the price of using AI",
  "Describes actively reviewing, validating or correcting AI output before accepting it.",
  "Review, validate, check correctness, correct the AI, stay vigilant.",
  "Rework because output is incomplete (use rework_required) unless review is stated.", "R25"),
 ("rework_required", "T2 Understanding as the price of using AI",
  "AI output needs cleanup, tuning, rework or additions by the developer.",
  "Clean up, tune, rework, additions, change it.",
  "Rejecting AI entirely (use quality_distrust).", "R19"),
 ("ai_aids_comprehension", "T2 Understanding as the price of using AI",
  "AI is used to help the developer understand code.",
  "Using AI to understand/explain snippets.", "AI used to write code.", "R33"),
 ("expertise_steers_ai", "T3 Experience as steering capacity",
  "The developer's own knowledge/experience is what makes AI output usable (specifying, decomposing, prompting).",
  "Specify stack/libraries, break tasks down, clear end goal, guide AI with experience.",
  "Reviewing after generation only (use review_and_validate).", "R35"),
 ("human_control", "T3 Experience as steering capacity",
  "Preference to stay in charge; AI is a subordinate/backup tool and the developer does most of the work.",
  "Stay in control, backup tool, I do >80%, just tools, accountability.",
  "Statements only about trust in output (use quality_distrust).", "R22"),
 ("quality_distrust", "T4 Long-term costs to code and coder",
  "Low trust in the correctness, reliability or quality of AI-generated code.",
  "Can't trust/rely, 'almost but not quite', low quality, dumb, worse result.",
  "Task-size limits without a quality judgement (use complexity_ceiling).", "R16"),
 ("maintainability_debt", "T4 Long-term costs to code and coder",
  "Concern that AI/vibe-coded code harms maintainability, architecture or creates technical debt.",
  "Maintain, technical debt, messy codebase, architecture, scale, sustainability.",
  "Security only (use security_risk).", "R29"),
 ("skill_erosion", "T4 Long-term costs to code and coder",
  "Concern that relying on AI reduces the developer's own coding, reasoning or problem-solving ability.",
  "Lose ability, reduces capability/logical skills, harms capabilities of programmers.",
  "Concern about code quality only.", "R15"),
 ("security_risk", "T4 Long-term costs to code and coder",
  "Concern about security or vulnerabilities in AI-generated code.", "Security, vulnerability.",
  "General quality concerns.", "R30"),
 ("productivity_gain", "T5 Speed and cognitive offloading",
  "AI saves time, speeds work up or makes work easier.", "Saves time, faster, days of work gained, easier life.",
  "Claims that AI is NOT faster (use no_productivity_gain).", "R36"),
 ("no_productivity_gain", "T5 Speed and cognitive offloading",
  "AI/vibe coding is not seen as faster than a skilled engineer.", "Not faster, no time saved.", "", "R21"),
 ("cognitive_offloading", "T5 Speed and cognitive offloading",
  "AI lets the developer stop thinking about code details and think at a higher level (or avoid effort).",
  "Think about the situation rather than the code; laziness to write code myself.", "", "R18"),
 ("professional_legitimacy", "T6 Professional legitimacy of 'vibe coding'",
  "Rejects vibe coding (or the term) as unprofessional, or resists the role being reduced to reviewing AI output.",
  "Ludicrous term, would not hire, dumb phrase, job reduced to reviewing AI code.", "", "R31"),
]
STANCES = {"VC_rejected": "States vibe coding is not (really) part of professional work",
           "VC_partial": "Uses it for a small/occasional part of work",
           "VC_adopted": "States it is a regular or accepted part of work"}

# ---------------- Coder A codes ----------------
# CODES holds Coder A's ROUND-1 stances (kept unchanged so the round-1 kappa can always be recomputed).
# FINAL_STANCE: after round 1, R01-R10 differences resolved to the human coder's stance (Coder B; kappa before
# discussion = 0.17), and R11-R40 re-coded by Coder A under the revised rule
# "VC_rejected only when no current use is described; any described use = VC_partial".
# Consistency check (review): R32 describes no use -> VC_rejected (its round-1 code); R27 is conditional use -> VC_partial.
FINAL_STANCE_CHANGES = {'R01': 'VC_partial', 'R02': 'VC_adopted', 'R05': 'VC_partial', 'R06': 'VC_adopted', 'R07': 'VC_partial', 'R12': 'VC_partial', 'R16': 'VC_partial', 'R19': 'VC_partial', 'R22': 'VC_partial', 'R26': 'VC_partial', 'R32': 'VC_rejected', 'R33': 'VC_partial', 'R35': 'VC_partial', 'R38': 'VC_partial', 'R27': 'VC_partial'}
CODES = {
 "R01": ("VC_rejected", "bounded_low_risk_use; review_and_validate"),
 "R02": ("VC_partial", "bounded_low_risk_use; starting_point_ideation"),
 "R03": ("VC_rejected", "bounded_low_risk_use; starting_point_ideation; maintainability_debt; security_risk"),
 "R04": ("VC_rejected", "quality_distrust; professional_legitimacy"),
 "R05": ("VC_rejected", "bounded_low_risk_use"),
 "R06": ("VC_partial", "unfamiliar_territory; productivity_gain; cognitive_offloading; understanding_as_precondition; review_and_validate; human_control"),
 "R07": ("VC_rejected", "quality_distrust; complexity_ceiling; maintainability_debt; human_control; bounded_low_risk_use"),
 "R08": ("VC_rejected", "understanding_as_precondition; maintainability_debt"),
 "R09": ("VC_rejected", "understanding_as_precondition; quality_distrust"),
 "R10": ("VC_partial", "starting_point_ideation; rework_required; productivity_gain"),
 "R11": ("VC_partial", "starting_point_ideation"),
 "R12": ("VC_rejected", "bounded_low_risk_use"),
 "R13": ("VC_partial", ""),
 "R14": ("VC_partial", "bounded_low_risk_use; expertise_steers_ai; complexity_ceiling; maintainability_debt; human_control"),
 "R15": ("VC_rejected", "skill_erosion"),
 "R16": ("VC_rejected", "quality_distrust"),
 "R17": ("VC_rejected", "professional_legitimacy"),
 "R18": ("VC_adopted", "cognitive_offloading; productivity_gain"),
 "R19": ("VC_rejected", "bounded_low_risk_use; complexity_ceiling; rework_required"),
 "R20": ("VC_rejected", "skill_erosion; human_control"),
 "R21": ("VC_rejected", "maintainability_debt; quality_distrust; no_productivity_gain"),
 "R22": ("VC_rejected", "human_control; bounded_low_risk_use"),
 "R23": ("VC_partial", ""),
 "R24": ("VC_adopted", "starting_point_ideation; productivity_gain; expertise_steers_ai"),
 "R25": ("VC_adopted", "starting_point_ideation; productivity_gain; review_and_validate"),
 "R26": ("VC_rejected", "understanding_as_precondition; starting_point_ideation; bounded_low_risk_use"),
 "R27": ("VC_adopted", "unfamiliar_territory; bounded_low_risk_use"),
 "R28": ("VC_rejected", "complexity_ceiling; quality_distrust"),
 "R29": ("VC_rejected", "maintainability_debt; understanding_as_precondition"),
 "R30": ("VC_adopted", "review_and_validate; security_risk"),
 "R31": ("VC_rejected", "professional_legitimacy"),
 "R32": ("VC_rejected", "complexity_ceiling; human_control"),
 "R33": ("VC_rejected", "bounded_low_risk_use; complexity_ceiling; ai_aids_comprehension"),
 "R34": ("VC_rejected", "complexity_ceiling; starting_point_ideation"),
 "R35": ("VC_rejected", "expertise_steers_ai; review_and_validate; rework_required; complexity_ceiling"),
 "R36": ("VC_partial", "starting_point_ideation; productivity_gain; bounded_low_risk_use"),
 "R37": ("VC_partial", "bounded_low_risk_use; productivity_gain"),
 "R38": ("VC_rejected", "human_control"),
 "R39": ("VC_adopted", "expertise_steers_ai; rework_required"),
 "R40": ("VC_partial", "skill_erosion; maintainability_debt; understanding_as_precondition; quality_distrust"),
}
MEMO = {
 "R13": "No codable content beyond stance.", "R23": "Reports improved AI output quality; single mention, kept as memo only.",
 "R06": "Junior: validation depends on own understanding; AI used out of 'laziness' - offloading.",
 "R40": "Junior: explicitly links vibe coding to loss of programmer capability and need for understanding.",
 "R35": "Senior: specifies stack/libraries up front - expertise used to constrain AI.",
 "R18": "Senior: frames offloading positively (think about the problem, not the code).",
}

theme_of = {c[0]: c[1] for c in CODEBOOK}
wb = load_workbook(src)
ws = wb["Corpus"]
hdr = [c.value for c in ws[1]]
ws.cell(1, hdr.index("Coder_A_Codes (Ayesha)") + 1, "Coder_A_Codes (Claude, AI-assisted)")
ws.cell(1, hdr.index("Coder_B_Codes (Arooj)") + 1, "Coder_B_Codes (human coder, blind)")
ws.insert_cols(hdr.index("Response_Text") + 2)
ws.cell(1, hdr.index("Response_Text") + 2, "Coder_A_Stance")
hdr = [c.value for c in ws[1]]
iA, iS, iM, iC = (hdr.index(x) + 1 for x in ["Coder_A_Codes (Claude, AI-assisted)", "Coder_A_Stance", "Memo", "Response_Code"])
for r in range(2, ws.max_row + 1):
    code = ws.cell(r, iC).value
    st, cs = CODES[code]
    ws.cell(r, iS, st); ws.cell(r, iA, cs); ws.cell(r, iM, MEMO.get(code, ""))
    ws.cell(r, ws.max_column if ws.cell(1, ws.max_column).value == "Final_Stance" else ws.max_column + 1, FINAL_STANCE_CHANGES.get(code, st))
    if ws.cell(1, ws.max_column).value != "Final_Stance": ws.cell(1, ws.max_column, "Final_Stance")
for r in ws.iter_rows(min_row=1):
    for c in r: c.alignment = Alignment(wrap_text=True, vertical="top")
ws.cell(1, iS).font = Font(bold=True, color="FFFFFF"); ws.cell(1, iS).fill = PatternFill("solid", fgColor="2F6690")
ws.column_dimensions[get_column_letter(iS)].width = 13

corpus = pd.DataFrame(ws.values)
corpus.columns = corpus.iloc[0]; corpus = corpus[1:]
quote = dict(zip(corpus.Response_Code, corpus.Response_Text))

cb = wb["Codebook"]
for code, theme, defi, inc, exc, ex in CODEBOOK:
    cb.append([code, defi, inc, exc, f"\"{quote[ex][:220]}\" ({ex})", theme])
for k, v in STANCES.items():
    cb.append([k, v, "Stance code: one per response", "", "", "Stance (attribute, not a theme)"])
for row in cb.iter_rows(min_row=2):
    for c in row: c.alignment = Alignment(wrap_text=True, vertical="top")

# Theme map counts from Coder A codes (provisional until agreement step)
rec = []
for rc, (st, cs) in CODES.items():
    grp = corpus.set_index("Response_Code").loc[rc, "Experience_Group"]
    for c in [x.strip() for x in cs.split(";") if x.strip()]:
        rec.append({"Response_Code": rc, "Experience_Group": grp, "Code": c, "Theme": theme_of[c]})
long = pd.DataFrame(rec)
code_counts = long.pivot_table(index=["Theme", "Code"], columns="Experience_Group", values="Response_Code",
                               aggfunc="nunique", fill_value=0)
code_counts["Total"] = code_counts.sum(axis=1)
code_counts["Sources"] = long.groupby(["Theme", "Code"]).Response_Code.apply(lambda s: ", ".join(sorted(set(s))))
theme_counts = long.pivot_table(index="Theme", columns="Experience_Group", values="Response_Code",
                                aggfunc="nunique", fill_value=0)
theme_counts["Total"] = theme_counts.sum(axis=1)
theme_counts["Sources"] = long.groupby("Theme").Response_Code.apply(lambda s: ", ".join(sorted(set(s))))
tm = wb["Theme_Map"]
formed = {
 "T1 Bounded delegation": "Clustered codes describing WHERE developers allow AI: small/low-risk scope, starting points, unfamiliar areas, and the complexity ceiling that marks the boundary.",
 "T2 Understanding as the price of using AI": "Clustered codes in which using AI output is made conditional on the developer understanding, reviewing or reworking it.",
 "T3 Experience as steering capacity": "Clustered codes where the developer's own expertise and control make AI usable (specifying, decomposing, staying in charge).",
 "T4 Long-term costs to code and coder": "Clustered codes about deferred costs: distrust of quality, maintainability/technical debt, security, and erosion of the developer's own skills.",
 "T5 Speed and cognitive offloading": "Clustered codes on the benefit side: time saved, offloading thinking about code, and the counter-claim that it is not faster.",
 "T6 Professional legitimacy of 'vibe coding'": "Responses rejecting the term/practice as unprofessional; kept separate because it is about identity, not use.",
}
for t, r in theme_counts.iterrows():
    codes_in = ", ".join(sorted(set(long[long.Theme == t].Code)))
    tm.append([t, codes_in, int(r.get("Junior", 0)), int(r.get("Senior", 0)), int(r.Total), formed[t] + f" Sources: {r.Sources}"])
for row in tm.iter_rows(min_row=2):
    for c in row: c.alignment = Alignment(wrap_text=True, vertical="top")
wb["Agreement"].cell(1, 2, "Coder_A_Codes (Claude)"); wb["Agreement"].cell(1, 3, "Coder_B_Codes (human, blind)")
for r in range(2, wb["Agreement"].max_row + 1):
    rc = wb["Agreement"].cell(r, 1).value
    wb["Agreement"].cell(r, 2, CODES[rc][1])
src_ws = wb["Source"]
src_ws.append([""])
src_ws.append(["CODING PROCEDURE: Coder A = Claude (Anthropic, Opus 5.5), AI-assisted inductive open coding of R01-R40, done before any human coding; codebook developed from the data."])
src_ws.append(["Coder B = a human team member who codes R01-R10 (25%) BLIND using CoderB_Blind_R01-R10.xlsx (codebook given, Coder A codes hidden). Cohen's kappa is computed between A and B; disagreements are discussed and Final_Agreed_Codes recorded."])
src_ws.append(["Disclose AI-assisted coding in the Methods section and treat the human coder's judgement as authoritative in disagreements."])
wb.save(f"{out}/PartB_Coded_Workbook_CoderA.xlsx")

# ---------------- Blind sheet for human Coder B ----------------
bw = Workbook(); b = bw.active; b.title = "Code_These_R01-R10"
b.append(["Response_Code", "Response_Text", "Your_Stance (VC_rejected / VC_partial / VC_adopted)", "Your_Codes (codebook names separated by ';')", "Your_Notes"])
sub = corpus[corpus.Agreement_Subset_20pct == "Yes"]
for r in sub.itertuples(): b.append([r.Response_Code, r.Response_Text, "", "", ""])
bc = bw.create_sheet("Codebook")
bc.append(["Code_Name", "Theme", "Definition", "Include_When", "Exclude_When"])
for code, theme, defi, inc, exc, ex in CODEBOOK: bc.append([code, theme, defi, inc, exc])
for k, v in STANCES.items(): bc.append([k, "Stance", v, "", ""])
bc.append(["(new code)", "", "If nothing fits, write a new code name and explain it in Your_Notes", "", ""])
for wsx, widths in [(b, [12, 90, 22, 45, 30]), (bc, [28, 34, 60, 45, 40])]:
    for i, w in enumerate(widths, 1): wsx.column_dimensions[get_column_letter(i)].width = w
    for row in wsx.iter_rows():
        for c in row: c.alignment = Alignment(wrap_text=True, vertical="top")
    for c in wsx[1]: c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="2F6690")
bw.save(f"{out}/CoderB_Blind_R01-R10.xlsx")

code_counts.to_csv(f"{out}/partB_code_counts.csv"); theme_counts.to_csv(f"{out}/partB_theme_counts.csv")
st = pd.DataFrame([(rc, corpus.set_index("Response_Code").loc[rc, "Experience_Group"], FINAL_STANCE_CHANGES.get(rc, s)) for rc, (s, _) in CODES.items()],
                  columns=["Response_Code", "Experience_Group", "Final_Stance"])
st.to_csv(f"{out}/partB_final_stance.csv", index=False)
print("Final stances (after round-1 agreement step):")
print(pd.crosstab(st.Final_Stance, st.Experience_Group, margins=True))
print(theme_counts.to_string()); print(code_counts.drop(columns="Sources").to_string())
