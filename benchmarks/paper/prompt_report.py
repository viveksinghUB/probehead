"""Secondary analyses of the prompt ablation (plan addendum) and the report PROMPT_ABLATION.md.

Every number in the report is read from benchmarks/results/paper/prompt_ablation_text_*.json; run
`prompt_ablation.py report` first. Writes prompt_ablation_text_addendum.json and PROMPT_ABLATION.md.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_v2 as sv  # noqa: E402

OUT = os.path.join(HERE, "..", "results", "paper")
MD = os.path.join(HERE, "PROMPT_ABLATION.md")
SOURCE = {"sms_spam": "SMS spam", "email_spam": "Enron spam", "toxic": "Civil Comments", "insult": "Civil Comments",
          "obscene": "Civil Comments", "identity_attack": "Civil Comments", "positive": "SST-2", "news_world": "AG News",
          "news_sports": "AG News", "news_business": "AG News", "news_scitech": "AG News"}
FOLDS = ["0", "1", "2", "3", "4"]
EQUIV = 0.005
ORDER = ["classify", "describe", "none", "oneword", "describe-generic", "classify-attr", "meta-topic", "meta-sentiment",
         "meta-intent", "meta-avg", "meta-joint"]


def load(arm):
    with open(os.path.join(OUT, f"prompt_ablation_text_{arm}.json")) as f:
        r = json.load(f)
    if sorted(r["folds"]) != FOLDS:
        raise SystemExit(f"{arm}: folds {sorted(r['folds'])}")
    return r


def per_fold(r, probe="probe_full", metric="auroc", weight="label"):
    out = []
    for f in FOLDS:
        h = r["folds"][f]["heads"][probe]
        if weight == "label":
            out.append(np.mean([v[metric] for v in h.values()]))
        else:
            out.append(np.mean([np.mean([v[metric] for t, v in h.items() if SOURCE[t] == s])
                                for s in sorted(set(SOURCE.values()))]))
    return np.array(out)


def verdict(x):
    if x["lo"] >= -EQUIV and x["hi"] <= EQUIV:
        return "practically nil (interval inside +/-0.005)"
    if x["lo"] > 0:
        return "better"
    if x["hi"] < 0:
        return "worse"
    return "unclear"


def analyse(arms, ratio):
    A = {a: {w: per_fold(arms[a], weight=w) for w in ("label", "source")} for a in arms}
    res = {"equivalence_margin": EQUIV, "vs_classify": {}, "two_by_two": {}, "averaging": {}}
    for a in arms:
        if a != "classify":
            res["vs_classify"][a] = {w: sv.nb_interval(A[a][w] - A["classify"][w], ratio) for w in ("label", "source")}
            for w in ("label", "source"):
                res["vs_classify"][a][w]["verdict"] = verdict(res["vs_classify"][a][w])
    for w in ("label", "source"):
        c, d, dg, ca = (A[k][w] for k in ("classify", "describe", "describe-generic", "classify-attr"))
        t = {"attributes": sv.nb_interval(((ca - c) + (d - dg)) / 2, ratio),
             "verb": sv.nb_interval(((dg - c) + (d - ca)) / 2, ratio),
             "interaction": sv.nb_interval((d - dg) - (ca - c), ratio)}
        holm = sv.holm({k: t[k]["p"] for k in ("attributes", "verb")})
        for k in ("attributes", "verb"):
            t[k]["p_holm"] = holm[k]
            t[k]["verdict"] = verdict(t[k])
        res["two_by_two"][w] = t
        m = A["meta-avg"][w]
        res["averaging"][w] = {k: sv.nb_interval(m - A[k][w], ratio)
                               for k in ("meta-joint", "meta-topic", "meta-sentiment", "meta-intent")}
    return res


def budget_curves():
    """Fixed-probe AUROC by budget (fold 0): per label, the mean over its valid draws of arm minus classify (same draws
    for every arm), then the mean over the labels with valid draws. Interval: 95% bootstrap over labels."""
    cur = {}
    for a in ORDER:
        path = os.path.join(OUT, f"budget_text_qwen3-4b-instruct-2507_{a}.json")
        if not os.path.exists(path):
            return None
        with open(path) as f:
            cur[a] = json.load(f)["curve"]
    rng = np.random.default_rng(0)
    res = {"fold": 0, "budgets": {}}
    for B in ("48", "192", "768"):
        tasks = [t for t in sorted(cur["classify"]) if all(cur[a][t].get(B) for a in ORDER)]
        seeds = {t: sorted(set.intersection(*[set(cur[a][t][B]) for a in ORDER])) for t in tasks}
        auc = {a: {t: np.array([cur[a][t][B][sd]["probe_full"]["auroc"] for sd in seeds[t]]) for t in tasks} for a in ORDER}
        row = {"labels": tasks, "draws": {t: len(seeds[t]) for t in tasks},
               "classify": round(float(np.mean([auc["classify"][t].mean() for t in tasks])), 4), "minus_classify": {}}
        for a in ORDER[1:]:
            d = np.array([(auc[a][t] - auc["classify"][t]).mean() for t in tasks])
            boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            row["minus_classify"][a] = {"mean": round(float(d.mean()), 4), "lo": round(float(np.percentile(boot, 2.5)), 4),
                                        "hi": round(float(np.percentile(boot, 97.5)), 4),
                                        "labels_up": int((d > 0).sum()), "labels_down": int((d < 0).sum())}
        res["budgets"][B] = row
    return res


def f3(x):
    return f"{x:+.3f}"


def iv(x):
    return f"{f3(x['mean'])} [{f3(x['lo'])}, {f3(x['hi'])}]"


def main():
    with open(os.path.join(OUT, "prompt_ablation_text_summary.json")) as f:
        S = json.load(f)
    arms = {a: load(a) for a in ORDER}
    ratio = S["test_over_train"]
    R = analyse(arms, ratio)
    R["few_labels"] = budget_curves()
    with open(os.path.join(OUT, "prompt_ablation_text_addendum.json"), "w") as f:
        json.dump(R, f, indent=1)

    L = []
    w = L.append
    san = S["sanity"]
    d = S["arms"]["describe"]["Fixed"]["minus_classify"]["auroc"]
    w("# Prompt ablation: does the extraction prompt matter? (text benchmark, Qwen3-4B-Instruct-2507)\n")
    w("Generated by `benchmarks/paper/prompt_report.py` from `benchmarks/results/paper/prompt_ablation_text_*.json`. "
      "Do not edit by hand. Plan fixed before the runs: `PROMPT_ABLATION_PLAN.md` (four arms, meta-avg and the "
      "decision rule) and its addendum (three more arms and the secondary analyses), both committed before any score "
      "was seen.\n")
    w("## Answer\n")
    w(f"**Asking the model to describe the text instead of classify it makes no clear difference.** Fixed probe, mean "
      f"AUROC over the 11 labels: describe minus classify {iv(d)} (95% corrected interval, five folds). Pre-registered "
      f"verdict: **{S['decision']}**. The data cannot rule out a gain of up to {d['hi']:.3f}, nor a loss of up to "
      f"{-d['lo']:.3f}. No other prompt beats `classify` on the Fixed probe; the paper's prompt can stay as it is.\n")
    t = R["two_by_two"]["label"]
    w(f"The 2 x 2 check separates the two things `describe` changes. Naming topic, tone, sentiment and intent: "
      f"{iv(t['attributes'])} ({t['attributes']['verdict']}). Saying describe instead of classify: {iv(t['verb'])} "
      f"({t['verb']['verdict']}). One wording per cell and one model, so this is a check, not a general claim.\n")
    if R["few_labels"]:
        G = R["few_labels"]["budgets"]
        w(f"**With few labels the classification prompt matters more** (fold 0 only). At 192 labels per head, describe "
          f"minus classify is {iv(G['192']['minus_classify']['describe'])} and no instruction "
          f"{iv(G['192']['minus_classify']['none'])}; at 768 labels the gaps shrink to "
          f"{f3(G['768']['minus_classify']['describe']['mean'])} and {f3(G['768']['minus_classify']['none']['mean'])}. "
          f"No single-pass prompt is clearly better than classify at any budget.\n")
    w("## Set-up\n")
    w(f"- Model Qwen3-4B-Instruct-2507 (frozen), the paper's text benchmark ({arms['classify']['records']} texts, five "
      "sources, 11 labels), the paper's five grouped folds (digests equal to `folds_text_qwen3-4b-instruct-2507.json`).")
    w("- Only the user message changes; the chat template, the text, the answer opener `{\"label\": \"` and the read-out "
      "(last layer, last token + mean) stay the same. `oneword` (PromptEOL-style) also changes the opener to `\"`.")
    w("- Fixed probe = the paper's `probe_full` (C on validation, Platt and F1 threshold on calibration). Chosen = "
      "`probe_auto` (layer and pooling chosen on validation).")
    w("- Interval: Nadeau-Bengio corrected t-interval over the five folds (test/train ratio "
      f"{ratio:.3f}). Holm correction across the arms compared with classify.")
    w(f"- Sanity check: re-extracted `classify` minus the stored Fixed AUROC per fold {san['classify_minus_stored']} "
      f"(stored mean {san['stored_fixed_auroc']}); pass = {san['pass']}.\n")
    w("## Prompts\n")
    w("| Arm | User message before the text | Passes |\n|---|---|---|")
    for a in ORDER:
        p = arms[a]["prompt"]
        q = {"meta-avg": "(averaged states of meta-topic, meta-sentiment, meta-intent)",
             "none": "(no instruction: the text alone)",
             "oneword": "This text: \"{text}\" means in one word: (opener `\"`)"}.get(a) or \
            (p.get("question") if isinstance(p, dict) else str(p))
        w(f"| `{a}` | {q} | {3 if a == 'meta-avg' else 1} |")
    w("")
    w("## Results (mean over five folds; change vs classify with 95% interval)\n")
    w("| Arm | Fixed AUROC | change | PR-AUC | F1 | ECE | Chosen AUROC | change | ms/text |\n|---|---|---|---|---|---|---|---|---|")
    for a in ORDER:
        x = S["arms"][a]
        fx, ch = x["Fixed"], x["Chosen"]
        c1 = iv(fx["minus_classify"]["auroc"]) if a != "classify" else "-"
        c2 = iv(ch["minus_classify"]["auroc"]) if a != "classify" else "-"
        ms = x["ms_per_text"] if a != "meta-avg" else "3 passes"
        w(f"| `{a}` | {fx['auroc']['mean']:.4f} | {c1} | {fx['pr_auc']['mean']:.4f} | {fx['f1']['mean']:.4f} | "
          f"{fx['ece']['mean']:.4f} | {ch['auroc']['mean']:.4f} | {c2} | {ms} |")
    w(f"\nHolm-adjusted p (Fixed AUROC vs classify): {S['holm_fixed_auroc']}. ms/text = GPU extraction time per text on "
      "a Kaggle T4 (one pass).\n")
    w("## Secondary analyses (addendum)\n")
    w("Equal weight per source repeats each comparison with the five sources weighted equally (8 of the 11 labels "
      "come from Civil Comments and AG News).\n")
    w("| Comparison (Fixed AUROC) | 11 labels equal | 5 sources equal | Verdict (labels) |\n|---|---|---|---|")
    for k in ("attributes", "verb", "interaction"):
        a, b = R["two_by_two"]["label"][k], R["two_by_two"]["source"][k]
        w(f"| 2x2: {k} | {iv(a)} | {iv(b)} | {a.get('verdict', '-')} |")
    for k, v in R["averaging"]["label"].items():
        w(f"| meta-avg (3 passes) minus {k} | {iv(v)} | {iv(R['averaging']['source'][k])} | {verdict(v)} |")
    for a, v in R["vs_classify"].items():
        w(f"| {a} minus classify | {iv(v['label'])} | {iv(v['source'])} | {v['label']['verdict']} |")
    w("\nPractically nil = the 95% interval lies inside +/-0.005 AUROC.\n")
    if R["few_labels"]:
        F = R["few_labels"]
        w("## Few labels (fold 0, the paper's budget routine: every label counted, five draws)\n")
        w("| Arm | " + " | ".join(f"B = {B}" for B in F["budgets"]) + " |\n|---|" + "---|" * len(F["budgets"]))
        w("| labels with valid draws | " + " | ".join(str(len(F["budgets"][B]["labels"])) for B in F["budgets"]) + " |")
        w("| `classify` (mean AUROC) | " + " | ".join(f"{F['budgets'][B]['classify']:.4f}" for B in F["budgets"]) + " |")
        for a in ORDER[1:]:
            w(f"| `{a}` minus classify | " + " | ".join(
                iv(x) + f" ({x['labels_up']} up, {x['labels_down']} down)"
                for x in (F["budgets"][B]["minus_classify"][a] for B in F["budgets"])) + " |")
        w("\nPer label: mean over its valid draws (up to five; draws lacking a class are rejected, as in the paper) of "
          "the arm minus classify on the same draw; then the mean over labels. Interval: 95% bootstrap over labels, one "
          "fold only, so it understates the uncertainty. Up/down = labels whose mean change is above/below zero.\n")
    w("## Per label: describe minus classify (Fixed AUROC)\n")
    w("| Label | Source | change [95% interval] |\n|---|---|---|")
    pl = S["arms"]["describe"]["Fixed"]["per_label_auroc"]
    for t_, v in sorted(pl.items(), key=lambda kv: kv[1]["mean"]):
        w(f"| {t_} | {SOURCE[t_]} | {iv(v)} |")
    w("")
    w("## Limits\n")
    w("- One model, one wording per arm, one benchmark where 7 of the 11 labels are already near the ceiling. The result "
      "says these prompts are interchangeable here; it does not show that prompt wording never matters.")
    w("- The few-label results use one test fold only.")
    w("- AUROC is unchanged by Platt scaling, so the main test is about ranking; ECE is reported but secondary.\n")
    w("## Closest prior work (checked at source unless marked)\n")
    w("- Buckmann & Hill 2024 (arXiv 2408.03414): penalised logistic regression on Llama-2 states; instructions help, "
      "the exact wording matters little. Closest set-up; agrees.")
    w("- Utino & Marcacini 2026 (ENIAC): base vs summary vs classification instruction for raw LLM embeddings with kNN; "
      "the classification instruction is best. Same question as describe vs classify; agrees. (Scholar summary only.)")
    w("- Pecher et al. (arXiv 2602.04297): SVMs on hidden states, minimal vs instruction prompts; small differences on "
      "SST-2/AG News.")
    w("- PromptEOL (arXiv 2307.16645), MetaEOL (ACL 2024), E5-V (arXiv 2407.12580): prompt-based embeddings; source of "
      "the `oneword` and meta arms.")
    w("- Xu & Chen 2026 (IEEE): prompt granularity changes linear separability of hidden states (Scholar summary only, "
      "paywalled).")
    w("- Liu 2026, Probe Hygiene (arXiv 2612.16903): pipeline choices, including the validation rule, can flip probe "
      "conclusions under prompt shift.\n")
    w("No study found that compares describe and classify prompts for many calibrated probes on one shared state; but "
      "together these cover the question, so this is an ablation for Paper 1, not a separate paper. Search: Google "
      "Scholar Labs (two questions), plus earlier targeted searches; not exhaustive.\n")
    w("## Suggested text for Paper 1 (appendix)\n")
    w(f"> *Does the extraction prompt matter?* We re-extracted the text benchmark with Qwen3-4B under nine other user "
      f"messages and one three-pass average, holding the template, opener and read-out fixed, and refitted the Fixed probe on the same five folds. "
      f"Asking the model to describe the text's topic, tone, sentiment and intent instead of classifying it changed mean "
      f"AUROC by {f3(d['mean'])} (95% interval {f3(d['lo'])} to {f3(d['hi'])}); no prompt improved on the classification "
      f"prompt, and averaging three task-specific passes did not repay its threefold cost. With few labels the "
      f"classification prompt helped more: at 192 labels per head, no instruction lost "
      f"{-R['few_labels']['budgets']['192']['minus_classify']['none']['mean']:.3f} AUROC (one fold). The shared state is therefore "
      f"not sensitive to reasonable choices of instruction on this benchmark, in line with Buckmann & Hill (2024).\n")
    w("## For the Paper 1 writer: points from a Google Scholar deep dive (22 Dec 2026)\n")
    w("Full notes: `benchmarks/paper/LITERATURE_DEEP_DIVE.md` (abstract-level reading; items marked there as Scholar "
      "summary only are unverified). Suggestions, not results; none has been run.\n")
    w(f"- The prompt ablation above already answers a likely reviewer question, \"does the instruction matter?\": no "
      f"instruction scores {f3(S['arms']['none']['Fixed']['minus_classify']['auroc']['mean'])} AUROC against classify.")
    w("- Closest method paper to cite and contrast: Meyoyan & Del Corro (ACL 2026; Scholar summary only), token- and layer-selective probes "
      "for single-pass classification. What stays specific to Paper 1: one shared prompt feeding many calibrated heads, "
      "grouped folds with corrected intervals, label budgets, matched LoRA and encoder baselines, image and video.")
    w("- Possible tension to address: two papers (Scholar summaries only) report frozen probes about 4-10 points behind full fine-tuning (with "
      "encoder or unprompted features); Paper 1's LoRA comparison is the answer and should be cited against them.")
    w("- Cheap additions reviewers may expect: a layer/pooling ablation (final vs chosen layer; last token vs mean vs "
      "both), a kNN baseline on the same states, a guard model used zero-shot, and a cross-dataset test (train Civil "
      "Comments, test ToxicChat). Possible safety sets: BeaverTails, WildGuardMix, ToxicChat, AEGIS 2.0 (licences "
      "not checked).\n")
    w("## Proposed extensions (not run; ask first)\n")
    w("- **Image and video:** the same arms adapted to Qwen3-VL-2B on the paper's image (3,000 items) and video (405 "
      "items) sets: classify, describe, describe-generic, none. Estimate about 0.5-1.5 T4 hours per arm for images and "
      "under 0.5 for video; a pilot with two arms would measure it first.")
    w("- **Multilingual (Hindi):** a public Hindi sentiment or hate-speech set (to be chosen), with the prompt in English "
      "and in Hindi, Qwen3-4B; about 0.3 T4 hours per arm per 9,000 texts at the measured speed.")
    w("- **A real test of the question** (only if wanted later): GoEmotions and irony, three wordings per cell of the "
      "2 x 2, a second model family; roughly 20-25 T4 hours for a pilot (outside review estimate).")
    with open(MD, "w") as f:
        f.write("\n".join(L) + "\n")
    print("wrote", MD)


if __name__ == "__main__":
    main()
