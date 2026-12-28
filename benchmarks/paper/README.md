# Which script and which files stand behind each table

Result files are in `../results/paper/`. `*` stands for the dataset and backbone in a file name.

    python benchmarks/paper/summarize_v2.py        # result files -> paper_v2_numbers.json
    python benchmarks/paper/paper_tables.py OUT    # paper_v2_numbers.json -> generated LaTeX tables
    python benchmarks/paper/paper_figures.py OUT   # figures

Both steps need only the stored result files: no GPU, no dataset download.

| Paper label | Content | Result files | Script that wrote them |
|---|---|---|---|
| `tab:text`, `tab:e3`, `tab:robust`, `tab:operational`, `tab:vision`, `tab:size` | five-fold comparisons | `folds_*`, `e1v2_*`, `e4_*` | `cpu_v2.py folds`, `e1_encoder.py`, `e4_lora.py` |
| `fig:budget`, `tab:draws_valid`, `tab:budgetcalib`, `tab:budget_robust` | label budgets, main benchmark | `budget_text_*`, `e1v2_text_budget*` | `cpu_v2.py budget`, `e1_encoder.py` |
| `tab:budget_stability` | how much the leads at 48 labels vary | `budget_text_*`, `budget_trec_*`, `budget_emotion_*` | `cpu_v2.py budget` |
| `tab:budget_new` | label budgets, two new datasets (`SMALLBUDGET_PLAN.md`) | `budget_trec_*`, `budget_emotion_*` | `cpu_v2.py budget` |
| `tab:budget_maps` | calibration maps at small budgets | `budgetcalib_*` | `ablation_v3.py budgetcalib` |
| `tab:zs_calib` | zero-shot prompting calibrated on the whole budget | `zscalib_*` | `ablation_v3.py zscalib` |
| `tab:budget_controls` | cross-fitting on the whole budget | `budgetcontrols_*`, `crossfit_*`, `budget48_*` | `ablation_v3.py budgetcontrols`, `crossfit`, `budget48` |
| `tab:budget_ties` | tie preferences at 48 labels | `budget48_*` | `ablation_v3.py budget48` |
| `tab:budget_fixed_layer` | fixed layers and a cross-validated layer at small budgets | `fixedlayer_*` | `ablation_v3.py fixedlayer` |
| `tab:budget_alloc` | every attempted 48-label draw, class-aware split | `budget48_*`, `zscalib_*` | `ablation_v3.py budget48`, `zscalib` |
| `tab:granite_checks` | the 48-label and shared-depth findings on Granite 3.3 | `budget48_*`, `budgetablation_*`, `fixedlayer_*`, `depthrules_*` (Granite and Qwen3-4B, main benchmark) | `ablation_v3.py budget48`, `budget --budgets 48`, `fixedlayer --budgets 48`, `depthrules` |
| `tab:ablation` | layer and pooling, fixed or selected | `ablation_*`, `ties_*` | `ablation_v3.py factorial`, `ties` |
| `tab:calibmaps` | calibration maps, full supervision | `ablation_*` | `ablation_v3.py factorial` |
| `tab:depthcap`, `tab:depthcap-shared` | one layer for the whole bank | `depthcap_*`, `speed_mix.json` | `ablation_v3.py depthcap`, `speed.py` |
| `tab:depthrules` | rules for choosing the depth | `depthrules_*`, `serve_*` | `ablation_v3.py depthrules` |
| `tab:cost_main`, `tab:calib_main`, `tab:depthquality` | F1, Brier score and log-loss of the shared-depth banks; what Platt scaling adds | `depthquality_*`, `serve_*`, `folds_*`, `e1v2_*`, `e4_lora_*` | `ablation_v3.py depthquality` |
| `tab:bank_risk` and text of the depth appendix | evaluation noise of the depth rules, and banks with a label that loses | `depthnoise_*` | `ablation_v3.py depthnoise` |
| `tab:cost_main`, `tab:serve` | trained systems, timed end to end | `serve_*` | `serve_v2.py` |
| (text of the cost section) | zero-shot prompting for every label, timed | `serve_zeroshot_goemotions.json` | `serve_v2.py zeroshot` |
| `tab:quality_cost` | backbone times | `speed_mix.json`, `speed_lora_mix.json` | `speed.py` |
| `tab:addcost` | time to add heads | `addcost_*` | `ablation_v3.py addcost` |
| `tab:qwen4` | larger backbone | `folds_*_qwen4-35b-a3b*`, `depthcap_goemotions_qwen4-35b-a3b.json` | `cpu_v2.py folds`, `ablation_v3.py depthcap` |
| `tab:lora_followup` | LoRA follow-ups (`LORA_PLAN.md`) | `e4_*` | `e4_lora.py`, `e4_lora_budget.py` |
| `tab:prompt` | prompt wording (`PROMPT_ABLATION_PLAN.md`) | `prompt_*` | `prompt_arms.py`, `prompt_ablation.py`, `prompt_report.py` |
| `tab:safety` | safety datasets and guard model (`SAFETY_PLAN.md`) | `guard_eval_*`, `e5_shift_*`, `safety_summary.json` | `e5_guard.py`, `e5_guard_eval.py`, `e5_shift.py`, `summarize_safety.py` |

The other tables describe the setup (labels, search spaces, probe variants, reporting categories) and hold no results.
Checks of the folds: `audit_folds.py` and `audit_encoders.py` (`fold_audit.json`).

`archived_appendix.tex` holds results of an earlier run on one fixed split that were cut from the paper
(Qwen3-8B and Qwen3-VL-8B, validation size, calibration maps, an unmatched encoder learning curve). Their files are
`e6_*`, `e7_*`, `e8_*`, `e1_curve_*` and `../results/*.json`. No claim of the paper rests on them.
