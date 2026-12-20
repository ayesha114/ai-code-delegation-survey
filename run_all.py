"""
Run the full analysis on a local computer.

Usage:
    python run_all.py data/survey_results_public.csv [out]

Runs the same steps, in the same order, as notebook/analysis_notebook.ipynb
(which is the version that runs on Kaggle). All results are written to the
output folder (default: out/). Paper figures go to out/paper_figures/.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
from statsmodels.stats.multitest import multipletests

EXPECTED_SHA256 = "2d1f65308877282edfb4470520eabbc08cb499118432a3dcec6a66c086aa2baa"
CODE = Path(__file__).resolve().parent / "code"
ITEMS = ["Hard_To_Understand_AI_Code", "Debugging_AI_Code_Takes_Longer",
         "AI_Solutions_Almost_Right", "Less_Confident_Problem_Solving"]


def run(script, *args):
    print(f"\n>>> {script}")
    subprocess.run([sys.executable, str(CODE / script), *map(str, args)], check=True)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    csv = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("out")
    out.mkdir(parents=True, exist_ok=True)

    # 1. Dataset check (notebook section 1)
    sha = hashlib.sha256(csv.read_bytes()).hexdigest()
    if sha != EXPECTED_SHA256:
        sys.exit(f"Survey file does not match the 2025 public file (sha256 {sha}).")
    raw = pd.read_csv(csv, low_memory=False)
    assert raw.shape == (49191, 172), f"Unexpected shape {raw.shape}"
    (out / "dataset_manifest.json").write_text(json.dumps(dict(
        source="Stack Overflow Developer Survey 2025, ODbL 1.0", sha256=sha,
        rows=raw.shape[0], columns=raw.shape[1],
        duplicate_ids=int(raw["ResponseId"].duplicated().sum())), indent=2))
    del raw
    print("Dataset check passed.")

    clean_csv = out / "AI_Comprehension_Global_Junior_Senior.csv"

    # 2. Analysis dataset (Tables 2-4)
    run("build_dataset.py", csv, out)
    clean = pd.read_csv(clean_csv)
    assert len(clean) == 13703 and clean.SO_ResponseId.is_unique
    assert clean.Experience_Group.value_counts().to_dict() == {"Senior": 12436, "Junior": 1267}
    assert clean.Comprehension_Cost_Index_0_4.eq(clean[ITEMS].sum(axis=1)).all()

    # 3. RQ1, RQ2, RQ3
    run("analysis.py", clean_csv, out)

    # 4. Robustness, and Table 9 (RQ2 interactions, Holm-adjusted)
    run("robust_analysis.py", clean_csv, out)
    r4 = json.loads((out / "robustness_results.json").read_text())["R4_interaction_with_controls"]
    t9 = pd.DataFrame([{"item": it, "interaction_OR": r4[it]["interaction"]["OR"],
                        "CI95": r4[it]["interaction"]["CI95"], "p": r4[it]["interaction"]["p"]}
                       for it in ITEMS])
    t9["p_holm"] = multipletests(t9.p, method="holm")[1]
    t9.to_csv(out / "table8_rq2_interactions.csv", index=False)
    print(t9.round(3).to_string(index=False))

    # 5. Additional checks and paper figures (Figs. 2-6)
    run("extra_analysis.py", csv, out)
    run("paper_figures.py", out, out / "paper_figures")

    # 6. Open-text comments (Appendix A; illustrative only)
    xlsx = out / "PartB_Qualitative_Corpus_and_Coding_Template.xlsx"
    run("qual_sample.py", clean_csv, xlsx)
    run("coding_coderA.py", xlsx, out)

    # 7. Agreement between the AI-assisted coding (A) and the human coder (B) on R01-R10
    from sklearn.metrics import cohen_kappa_score
    a_st = ["rejected", "partial", "rejected", "rejected", "rejected", "partial", "rejected", "rejected", "rejected", "partial"]
    b_st = ["partial", "adopted", "rejected", "rejected", "partial", "adopted", "partial", "rejected", "rejected", "partial"]
    a_th = ["T2", "T1", "T4", "T4", "T1", "T5", "T4", "T2", "T2", "T1"]
    b_th = ["T1", "T2", "T6", "T4", "T3", "T5", "T2", "T3", "T6", "T5"]
    pd.DataFrame({"Response": [f"R{i:02d}" for i in range(1, 11)], "A_stance": a_st, "B_stance": b_st,
                  "A_main_theme": a_th, "B_main_theme": b_th}).to_csv(out / "agreement_R01-R10.csv", index=False)
    print(f"Cohen's kappa: stance {cohen_kappa_score(a_st, b_st):.3f}, main theme {cohen_kappa_score(a_th, b_th):.3f}")

    print(f"\nDone. Results are in {out.resolve()}")


if __name__ == "__main__":
    main()
