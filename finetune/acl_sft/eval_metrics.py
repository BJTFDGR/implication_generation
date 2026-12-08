#!/usr/bin/env python
"""
Evaluate implicature predictions with three metrics.

1. Log-likelihood (LL)
   How confidently each model predicts the gold implicature given the utterance.
   Input format: [Utterance] [Implicature]
   LL = sum of log P(implicature tokens | utterance), from the same model that was
   evaluated (base model for exp1, fine-tuned checkpoint for exp2/exp3).
   Reported as the summed LL and the per-token LL (summed LL / number of tokens),
   averaged over the gold implicatures of each item. Higher (closer to 0) = more confident.

2. ROUGE-1 / ROUGE-2 / ROUGE-3 (F1)
   n-gram overlap (n = 1, 2, 3) between the generated implicature (greedy decoding,
   the cleaned "output" field) and the gold implicature. With several gold
   implicatures per item, the best-matching one is used (max).
   Input format: [Generated Implicature] [Ground Truth Implicature]

3. BERTScore (P / R / F1)
   Token-level similarity of contextual embeddings between the generated and the
   gold implicature (Zhang et al., 2020). Several references -> best match (max).
   Input format: [Generated Implicature] [Ground Truth Implicature]

Empty generations get 0 for ROUGE and BERTScore.

Input: predictions.jsonl files written by implicature_experiments.py
(fields: model, experiment, checkpoint, id, prompt, output, raw, gold).

Usage (on the server, GPU 1):
  conda activate olmicro
  export CUDA_VISIBLE_DEVICES=1
  python eval_metrics.py \
      --predictions implicature_3exp/runs/20261203-130035/predictions.jsonl \
                    implicature_3exp/runs/20261201-150031/predictions.jsonl \
                    implicature_3exp/runs/20261201-144705/predictions.jsonl \
      --out_dir implicature_3exp/metrics
"""
import argparse
import gc
import json
import re
from collections import OrderedDict
from pathlib import Path

import pandas as pd
import torch

QUESTION_SPLIT = re.compile(r"\s*What is the implicature of the given prompt\?", re.I)
ROUGE_KEYS = ["rouge1", "rouge2", "rouge3"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--predictions", nargs="+", required=True, help="One or more predictions.jsonl files")
    p.add_argument("--out_dir", default="implicature_3exp/metrics")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--skip_ll", action="store_true", help="Skip log-likelihood (no model loading)")
    p.add_argument("--bertscore_model", default="roberta-large",
                   help="BERTScore backbone (roberta-large is the default for English)")
    p.add_argument("--rescale", action="store_true",
                   help="BERTScore rescale_with_baseline (easier to read; values can be negative)")
    return p.parse_args()


# --------------------------------------------------------------------------- data
def utterance_from_prompt(prompt):
    """The prompt is '{utterance} What is the implicature of the given prompt? [cue]'."""
    return QUESTION_SPLIT.split(prompt, maxsplit=1)[0].strip()


def golds_of(row):
    g = row.get("gold", [])
    if isinstance(g, str):
        g = [g]
    return [x.strip() for x in g if isinstance(x, str) and x.strip()]


def load_rows(paths):
    rows = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                golds = golds_of(r)
                if not golds:
                    continue
                rows.append({
                    "source_file": str(path),
                    "model": r["model"],
                    "experiment": r["experiment"],
                    "checkpoint": r["checkpoint"],
                    "id": r["id"],
                    "utterance": utterance_from_prompt(r["prompt"]),
                    "output": (r.get("output") or "").strip(),
                    "golds": golds,
                })
    return rows


# --------------------------------------------------------------------------- log-likelihood
def load_model(path, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, trust_remote_code=True)
    return tok, model.to(device).eval()


@torch.inference_mode()
def loglik(tok, model, context, target, device):
    """Sum of log P(target tokens | context) and the number of target tokens.
    Input is [context] [target]; only the target tokens are scored."""
    ctx = tok(context, add_special_tokens=True)["input_ids"]
    tgt = tok(" " + target, add_special_tokens=False)["input_ids"]
    ids = torch.tensor([ctx + tgt], device=device)
    logits = model(input_ids=ids).logits[0].float()
    logprobs = torch.log_softmax(logits[:-1], dim=-1)          # position j predicts token j+1
    token_lp = logprobs.gather(1, ids[0, 1:, None]).squeeze(1)
    target_lp = token_lp[len(ctx) - 1:]                        # the target tokens only
    return target_lp.sum().item(), len(tgt)


def add_loglik(rows, device):
    by_ckpt = OrderedDict()
    for r in rows:
        by_ckpt.setdefault(r["checkpoint"], []).append(r)
    for ckpt, group in by_ckpt.items():
        print(f"[LL] {group[0]['model']} {group[0]['experiment']}: {ckpt}", flush=True)
        tok, model = load_model(ckpt, device)
        for i, r in enumerate(group, 1):
            sums, per_tok = [], []
            for g in r["golds"]:
                s, n = loglik(tok, model, r["utterance"], g, device)
                sums.append(s)
                per_tok.append(s / max(n, 1))
            r["LL_sum"] = sum(sums) / len(sums)
            r["LL_per_token"] = sum(per_tok) / len(per_tok)
            if i % 25 == 0 or i == len(group):
                print(f"    {i}/{len(group)}", flush=True)
        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# --------------------------------------------------------------------------- ROUGE
def add_rouge(rows):
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(ROUGE_KEYS, use_stemmer=True)
    for r in rows:
        best = {k: 0.0 for k in ROUGE_KEYS}
        if r["output"]:
            for g in r["golds"]:
                s = scorer.score(g, r["output"])                # score(reference, candidate)
                for k in ROUGE_KEYS:
                    best[k] = max(best[k], s[k].fmeasure)
        r["ROUGE-1"], r["ROUGE-2"], r["ROUGE-3"] = best["rouge1"], best["rouge2"], best["rouge3"]


# --------------------------------------------------------------------------- BERTScore
def add_bertscore(rows, args):
    from bert_score import score as bert_score
    cands = [r["output"] if r["output"] else "." for r in rows]   # placeholder; set to 0 below
    refs = [r["golds"] for r in rows]                               # list of lists -> max over refs
    P, R, F = bert_score(cands, refs, model_type=args.bertscore_model, lang="en",
                         rescale_with_baseline=args.rescale, device=args.device,
                         batch_size=32, verbose=False)
    for r, p, rc, f in zip(rows, P.tolist(), R.tolist(), F.tolist()):
        if not r["output"]:
            p = rc = f = 0.0
        r["BERTScore_P"], r["BERTScore_R"], r["BERTScore_F1"] = p, rc, f


# --------------------------------------------------------------------------- main
def main():
    args = parse_args()
    if not torch.cuda.is_available():
        args.device = "cpu"
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = load_rows(args.predictions)
    print(f"{len(rows)} predictions from {len(args.predictions)} file(s)")

    if not args.skip_ll:
        add_loglik(rows, args.device)
    print("[ROUGE] scoring", flush=True)
    add_rouge(rows)
    print("[BERTScore] scoring", flush=True)
    add_bertscore(rows, args)

    df = pd.DataFrame(rows)
    df["golds"] = df["golds"].apply(lambda g: " || ".join(g))
    df["empty_output"] = df["output"].eq("")
    df.to_csv(out / "metrics_per_item.csv", index=False)

    metric_cols = [c for c in ["LL_sum", "LL_per_token", "ROUGE-1", "ROUGE-2", "ROUGE-3",
                               "BERTScore_P", "BERTScore_R", "BERTScore_F1"] if c in df.columns]
    summary = (df.groupby(["model", "experiment"])
                 .agg(n=("id", "count"), empty=("empty_output", "sum"),
                      **{c: (c, "mean") for c in metric_cols})
                 .reset_index())
    summary.to_csv(out / "metrics_summary.csv", index=False)

    with pd.ExcelWriter(out / "metrics.xlsx", engine="openpyxl") as xw:
        summary.to_excel(xw, sheet_name="Summary", index=False)
        df.to_excel(xw, sheet_name="Per item", index=False)

    pd.set_option("display.width", 200)
    print("\n" + summary.round(3).to_string(index=False))
    print(f"\nSaved:\n  {out / 'metrics.xlsx'}\n  {out / 'metrics_summary.csv'}\n  {out / 'metrics_per_item.csv'}")


if __name__ == "__main__":
    main()
