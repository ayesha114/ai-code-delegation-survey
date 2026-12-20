# Developer Experience, AI Code Delegation and Reported Difficulties with AI-Generated Code: A Survey-Based Study

Analysis code for the paper by **Ayesha Kalsoom, Arooj Fatima and Isma Ul Hassan** (National University of Computer and Emerging Sciences, Islamabad, Pakistan).

The study is a secondary analysis of the public **2025 Stack Overflow Developer Survey**. It compares the AI-related difficulties that junior (1–2 years) and senior (5+ years) professional developers report, and asks whether that difference depends on how much of their code writing they delegate to AI. All measures are self-reported and observational.

![Study design](docs/study_design.png)

## Repository contents

| Path | What it is |
|---|---|
| `run_all.py` | Runs the whole analysis on a local computer, in the same order as the notebook |
| `code/` | The analysis scripts (identical to the ones the notebook writes and runs) |
| `notebook/analysis_notebook.ipynb` | The Kaggle notebook, outputs cleared ([run it on Kaggle](https://www.kaggle.com/code/ayeshakalsoom/assignment3-ese)) |
| `figures/` | Figures 2–6 of the paper, as produced by the notebook |
| `docs/study_design.png` | Figure 1 (study design) |
| `data/` | Put the survey file here (it is not included; see below) |

## How to reproduce

**1. Get the data.** Download the 2025 survey from <https://survey.stackoverflow.co/2025/> (Open Database License 1.0), unzip it and copy `survey_results_public.csv` (49,191 rows, 172 columns) into `data/`.

**2. Install the packages** (Python 3.10 or later):

```bash
pip install -r requirements.txt
```

**3. Run everything:**

```bash
python run_all.py data/survey_results_public.csv out
```

This checks that the file is the original 2025 survey (by its SHA-256 fingerprint), then writes all results to `out/` and the paper's figures to `out/paper_figures/`. It takes a few minutes. Random seeds are fixed (2026).

**Or on Kaggle:** open the [notebook](https://www.kaggle.com/code/ayeshakalsoom/assignment3-ese), attach `survey_results_public.csv` as an input, and click **Run All**.

## Where each result in the paper comes from

| Paper | Script | Output file in `out/` |
|---|---|---|
| Table 2: Selection of the analysis sample | `build_dataset.py` | `sample_flow.csv` |
| Table 3: Variables and coding | `build_dataset.py` | `variables_and_scales.csv` |
| Table 4: Experience × delegation groups | `analysis.py` | `results.json` (`descriptives` → `delegation_counts`) |
| Table 5: Difficulty count; Mann–Whitney, Cliff's δ, Welch test | `analysis.py` | `results.json` (`descriptives`, `primary_test_H1`) |
| Table 6: Item-level differences | `analysis.py` | `results.json` (`item_tests`) |
| Table 7: Difficulties by years of experience | `extra_analysis.py` | `E2_count_by_experience_band.csv` |
| Table 8: Shares per experience × delegation group | `analysis.py` | `results.json` (`rq3_cells`) |
| Table 9: RQ2 interactions (Holm-adjusted) | `robust_analysis.py` + `run_all.py` | `table8_rq2_interactions.csv` |
| RQ2 minimal models | `analysis.py` | `results.json` (`rq3_moderation`) |
| RQ2 power, equivalence, three-level delegation | `extra_analysis.py` | `extra_results.json` (`E3_rq2_sensitivity`) |
| RQ3 self-rated productivity | `analysis.py` | `results.json` (`productivity_test`) |
| RQ1 robustness (adjusted, ordinal, weighted models) | `robust_analysis.py` | `robustness_results.json` |
| Response-style check | `extra_analysis.py` | `extra_results.json` (`E1_response_style`) |
| Skipped vs. answered (Section 4.1) | `extra_analysis.py` | `extra_results.json` (`E4_skipped_vs_answered`) |
| Figures 2–6 | `paper_figures.py` | `paper_figures/paper_fig2_items.png` … `paper_fig6_rq2_equivalence.png` |
| Table 10 (Appendix A): illustrative comments | `qual_sample.py`, `coding_coderA.py` | `PartB_Coded_Workbook_CoderA.xlsx` |
| Coder agreement (κ = 0.17 and 0.07) | `run_all.py` | `agreement_R01-R10.csv` |

Figure 1 is drawn in the manuscript's LaTeX source from the counts in Tables 2 and 4.

The open-text comments (Appendix A) were first coded with AI assistance (`coding_coderA.py`) and ten of them were then coded independently by a human coder. Agreement was low, so the paper shows the comments only as illustrations and uses them as evidence for no finding.

## Data licence

The survey data belong to Stack Overflow and are released under the [Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/). They are not redistributed in this repository.

## Licence

The code in this repository is released under the MIT License (see `LICENSE`).
