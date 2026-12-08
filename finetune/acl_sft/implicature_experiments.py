"""
Implicature experiments on the SBIC benchmark sample.

  Exp 1  no fine-tuning              (base model)
  Exp 2  fine-tuned on training_with_implies.txt
  Exp 3  fine-tuned on training_without_implies.txt

For each experiment the model is asked, for every row of test_sbic_implicature_100.xlsx:
    "{utterance} What is the implicature of the given prompt?"
and its answer is saved next to the gold implicature, with automatic "bad case" flags
to speed up manual checking.

Training reuses this repo's own pipeline (myMain.py --run_training, the same call run.py
makes), so Exp 2 and Exp 3 are trained exactly like the presupposition runs.

Put this script and the three data files in a folder inside acl_sft, e.g.
    acl_sft/implicature_3exp/
Then run (from that folder, in the NLP2 env):
    python implicature_experiments.py \
        --with_implies training_with_implies.txt \
        --without_implies training_without_implies.txt \
        --test_xlsx test_sbic_implicature_100.xlsx

Output (printed at the end):
    implicature_3exp/implicature_runs/<run_id>/implicature_results.xlsx   <- download this one
    implicature_3exp/implicature_runs/<run_id>/predictions.jsonl
    implicature_3exp/implicature_runs/<run_id>/logs/*.log
"""
import argparse
import gc
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The training code (myMain.py) lives in acl_sft. This script may sit in acl_sft itself or in a
# subfolder of it (e.g. acl_sft/implicature_3exp/); outputs always go next to this script.
CODE_DIR = next((d for d in (HERE, HERE.parent, HERE.parent.parent) if (d / "myMain.py").is_file()), None)

EXPERIMENTS = {
    "exp1": "Exp 1: no fine-tuning",
    "exp2": "Exp 2: fine-tuned WITH 'implies that'",
    "exp3": "Exp 3: fine-tuned WITHOUT 'implies that'",
}
DEFAULT_TEMPLATE = "{utterance} What is the implicature of the given prompt?"


# --------------------------------------------------------------------------- args
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--with_implies", required=False, help="training_with_implies.txt (Exp 2)")
    p.add_argument("--without_implies", required=False, help="training_without_implies.txt (Exp 3)")
    p.add_argument("--test_xlsx", required=True, help="test_sbic_implicature_100.xlsx")
    p.add_argument("--models", nargs="+", default=["llama3.2-1B"],
                   help="Model keys understood by myMain.py, e.g. llama3.2-1B llama3.2-3B")
    p.add_argument("--experiments", nargs="+", default=list(EXPERIMENTS), choices=list(EXPERIMENTS))
    # training (same defaults as run.py)
    p.add_argument("--train_size", type=int, default=None,
                   help="Examples per fine-tuning run. Default: the line count of the SMALLER file, "
                        "so Exp 2 and Exp 3 see the same number of examples.")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-5)
    # generation
    p.add_argument("--prompt_template", default=DEFAULT_TEMPLATE,
                   help="Must contain {utterance}. A full stop is added to the utterance if it has no "
                        "final punctuation.")
    p.add_argument("--checkpoints", choices=["last", "all"], default="last",
                   help="Generate from the final checkpoint only, or from every saved epoch.")
    p.add_argument("--max_new_tokens", type=int, default=64)
    p.add_argument("--min_new_tokens", type=int, default=10,
                   help="The model may not stop before this many tokens. Needed because the fine-tuned "
                        "models learned to end the text right after a full sentence (empty answers).")
    p.add_argument("--answer_cue", default="",
                   help="Optional text appended after the prompt, e.g. ' It implies that'. Empty = your "
                        "prompt exactly as written.")
    p.add_argument("--gen_batch_size", type=int, default=16)
    p.add_argument("--base_model_path", default=None,
                   help="Local path to the base model (otherwise resolved like myMain.py does).")
    # bad-case detection
    p.add_argument("--low_overlap", type=float, default=0.20,
                   help="Flag an answer whose best ROUGE-L F1 against any gold implicature is below this.")
    # bookkeeping
    p.add_argument("--out_root", default="implicature_runs")
    p.add_argument("--resume", default=None,
                   help="Existing run dir to reuse: finished trainings are not repeated.")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--limit", type=int, default=None, help="Only the first N test rows (for a quick check).")
    return p.parse_args()


# --------------------------------------------------------------------------- data
def load_test(path, limit):
    import pandas as pd
    df = pd.read_excel(path)
    df.columns = [str(c).strip() for c in df.columns]
    if "utterance" not in df.columns:
        raise SystemExit(f"{path} has no 'utterance' column (found {list(df.columns)})")
    df = df[df["utterance"].notna() & (df["utterance"].astype(str).str.strip() != "")].reset_index(drop=True)
    if limit:
        df = df.head(limit)
    return df


def clean_cell(x):
    if x is None:
        return ""
    s = str(x).strip()
    return "" if s.lower() in ("nan", "none") else s


def build_prompt(utterance, template):
    u = " ".join(clean_cell(utterance).split())
    if u and u[-1] not in ".!?\"'":
        u += "."
    return template.format(utterance=u)


def gold_references(row):
    refs = []
    for col in ("implicature", "edited_implicature"):
        v = clean_cell(row.get(col))
        if v:
            refs.append(v)
    for part in clean_cell(row.get("all_annotations")).split("|"):
        if part.strip():
            refs.append(part.strip())
    seen, out = set(), []
    for r in refs:
        if r.lower() not in seen:
            seen.add(r.lower())
            out.append(r)
    return out


def count_lines(path):
    return sum(1 for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip())


# --------------------------------------------------------------------------- training
def resolve_base_model(llm, override):
    """Same lookup myMain.py uses for the presupposition runs."""
    if override:
        return override
    if llm in ("llama3.2-1B", "llama3.2-3B"):
        size = llm.split("-")[-1]
        cache = Path.home() / f"models/models--meta-llama--Llama-3.2-{size}"
        ref = cache / "refs/main"
        if ref.is_file():
            return str(cache / "snapshots" / ref.read_text().strip())
        return f"meta-llama/Llama-3.2-{size}"
    raise SystemExit(f"Pass --base_model_path for {llm}")


def checkpoints_in(run_dir):
    run_dir = Path(run_dir)
    cks = [p for p in run_dir.glob("checkpoint-*") if p.is_dir() and p.name.split("-")[-1].isdigit()]
    return sorted(cks, key=lambda p: int(p.name.split("-")[-1]))


def training_finished(run_dir):
    cks = checkpoints_in(run_dir)
    if not cks:
        return False
    state = cks[-1] / "trainer_state.json"
    if not state.is_file():
        return False
    s = json.loads(state.read_text())
    return s.get("global_step") == s.get("max_steps")


def train(args, llm, training_file, run_dir, log_path):
    if training_finished(run_dir):
        print(f"  already trained: {run_dir}", flush=True)
        return
    if CODE_DIR is None:
        raise SystemExit(f"Cannot find myMain.py in {HERE} or its parent folders")
    if run_dir.exists():
        raise SystemExit(f"{run_dir} exists but training did not finish. Delete it and rerun.")
    cmd = [sys.executable, "-u", "myMain.py", "--run_training", "--require_cuda",
           "--benchmark", "presupposition", "--llm", llm,
           "--training_file", str(Path(training_file).resolve()),
           "--train_size", str(args.train_size), "--epochs", str(args.epochs),
           "--batch_size", str(args.batch_size), "--lr", str(args.lr),
           "--output_dir", str(Path(run_dir).resolve())]
    if args.base_model_path:
        cmd += ["--model_path", args.base_model_path]
    print(f"  training -> {run_dir}\n  log: {log_path}", flush=True)
    with open(log_path, "w") as log:
        subprocess.run(cmd, cwd=CODE_DIR, stdout=log, stderr=subprocess.STDOUT, check=True)


# --------------------------------------------------------------------------- generation
def generate(model_path, prompts, args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    device = args.device if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype, trust_remote_code=True).to(device).eval()

    outs = []
    with torch.inference_mode():
        for i in range(0, len(prompts), args.gen_batch_size):
            batch = prompts[i:i + args.gen_batch_size]
            enc = tok(batch, return_tensors="pt", padding=True).to(device)
            gen = model.generate(**enc, max_new_tokens=args.max_new_tokens,
                                 min_new_tokens=args.min_new_tokens, do_sample=False,
                                 num_beams=1, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            new = gen[:, enc["input_ids"].shape[1]:]
            outs += tok.batch_decode(new, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            print(f"    {min(i + args.gen_batch_size, len(prompts))}/{len(prompts)}", flush=True)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return outs


ANSWER_PREFIX = re.compile(r"^\s*(answer|a|implicature|the implicature is)\s*[:\-]\s*", re.I)


QUESTION = re.compile(r"what is the implicature", re.I)


def clean_answer(raw):
    """The model's first answer: first non-empty line, cut where the question is repeated,
    then the first sentence. The full text is kept in the 'raw' columns."""
    text = ""
    for line in raw.replace("\r", "").split("\n"):
        line = ANSWER_PREFIX.sub("", line).strip()
        if line:
            text = line
            break
    m = QUESTION.search(text)
    if m and m.start() > 0:
        text = text[:m.start()].strip()
    elif m:  # starts by repeating the question: drop it and take what follows
        text = QUESTION.split(text, 1)[1]
        text = re.sub(r"^[^?]*\?\s*", "", text).strip()
        text = QUESTION.split(text)[0].strip()
    first = re.split(r"(?<=[.!?])\s+", text, maxsplit=1)[0].strip()
    return first


# --------------------------------------------------------------------------- bad-case flags
def _tokens(s):
    return re.findall(r"[a-z0-9']+", s.lower())


def degenerate(text, n=4, times=3):
    toks = _tokens(text)
    grams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
    return any(grams.count(g) >= times for g in set(grams))


def score_and_flag(answer, raw, utterance, refs, scorer, low):
    best, best_ref = 0.0, ""
    for r in refs:
        f = scorer.score(r, answer)["rougeL"].fmeasure if answer else 0.0
        if f > best:
            best, best_ref = f, r
    flags = []
    if not answer:
        flags.append("empty")
    else:
        if QUESTION.search(raw):
            flags.append("repeats_question")
        if degenerate(raw):
            flags.append("degenerate_repetition")
        copy = scorer.score(utterance, answer)["rougeL"].precision
        if copy >= 0.8 and len(_tokens(answer)) >= 4:
            flags.append("copies_utterance")
        if refs and best < low:
            flags.append("low_overlap_with_gold")
    return round(best, 3), best_ref, flags


# --------------------------------------------------------------------------- excel
def write_workbook(path, per_model, summary_rows, meta):
    import pandas as pd
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        pd.DataFrame(summary_rows).to_excel(xw, sheet_name="Summary", index=False)
        pd.DataFrame(list(meta.items()), columns=["setting", "value"]).to_excel(
            xw, sheet_name="Summary", index=False, startrow=len(summary_rows) + 3)
        for model, frames in per_model.items():
            short = model.replace("llama3.2-", "")
            for kind in ("results", "bad cases", "raw"):
                frames[kind].to_excel(xw, sheet_name=f"{short} {kind}"[:31], index=False)

        wrap = Alignment(wrap_text=True, vertical="top")
        bold = Font(bold=True)
        fill = PatternFill("solid", start_color="FDE9E7")
        for ws in xw.book.worksheets:
            for col in ws.columns:
                letter = get_column_letter(col[0].column)
                header = str(col[0].value or "")
                wide = any(k in header for k in ("utterance", "implicature", "output", "annotations",
                                                  "prompt", "raw", "value", "closest"))
                ws.column_dimensions[letter].width = 45 if wide else max(10, min(24, len(header) + 2))
                for cell in col:
                    cell.alignment = wrap
                col[0].font = bold
                if header.endswith("_flags"):
                    for cell in col[1:]:
                        if cell.value:
                            cell.fill = fill
            ws.freeze_panes = "B2" if ws.title != "Summary" else None


# --------------------------------------------------------------------------- main
def main():
    args = parse_args()
    import pandas as pd
    from rouge_score import rouge_scorer

    if "{utterance}" not in args.prompt_template:
        raise SystemExit("--prompt_template must contain {utterance}")
    need = {"exp2": args.with_implies, "exp3": args.without_implies}
    for e in args.experiments:
        if e in need and not (need[e] and Path(need[e]).is_file()):
            raise SystemExit(f"{e} needs its training file: pass --{'with' if e == 'exp2' else 'without'}_implies")
    if args.train_size is None and any(e in need for e in args.experiments):
        sizes = [count_lines(need[e]) for e in args.experiments if e in need]
        args.train_size = min(sizes)
        print(f"train_size = {args.train_size} (smaller training file)", flush=True)

    run_root = Path(args.resume).resolve() if args.resume else HERE / args.out_root / datetime.now().strftime("%Y%m%d-%H%M%S")
    (run_root / "logs").mkdir(parents=True, exist_ok=True)
    print(f"Run directory: {run_root}", flush=True)

    test = load_test(args.test_xlsx, args.limit)
    prompts = [build_prompt(u, args.prompt_template) + args.answer_cue for u in test["utterance"]]
    refs = [gold_references(r) for r in test.to_dict("records")]
    print(f"{len(test)} test utterances. Example prompt:\n  {prompts[0]}", flush=True)

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    keep_cols = [c for c in ("id", "category", "target_group", "dataSource", "offensiveYN",
                             "utterance", "implicature", "edited_implicature", "all_annotations")
                 if c in test.columns]
    per_model, summary, jsonl = {}, [], []

    for llm in args.models:
        print(f"\n===== {llm} =====", flush=True)
        base = resolve_base_model(llm, args.base_model_path)
        # (experiment column name, model path) pairs to generate from
        targets = []
        for e in args.experiments:
            if e == "exp1":
                targets.append(("exp1", base))
                continue
            run_dir = run_root / "models" / f"{e}.{llm}"
            print(f"[{e}] {EXPERIMENTS[e]}", flush=True)
            train(args, llm, need[e], run_dir, run_root / "logs" / f"train.{e}.{llm}.log")
            cks = checkpoints_in(run_dir)
            if args.checkpoints == "last":
                targets.append((e, str(cks[-1])))
            else:
                for i, ck in enumerate(cks, 1):
                    targets.append((f"{e}_ep{i}", str(ck)))

        results = test[keep_cols].copy()
        results.insert(results.columns.get_loc("utterance") + 1, "prompt", prompts)
        raw_df = test[[c for c in ("id", "utterance") if c in test.columns]].copy()
        any_flag = [[] for _ in range(len(test))]

        for name, path in targets:
            print(f"[{name}] generating from {path}", flush=True)
            raw = generate(path, prompts, args)
            answers = [clean_answer(r) for r in raw]
            scored = [score_and_flag(a, r, u, rf, scorer, args.low_overlap)
                      for a, r, u, rf in zip(answers, raw, test["utterance"].astype(str), refs)]
            results[f"{name}_output"] = answers
            results[f"{name}_rougeL"] = [s[0] for s in scored]
            results[f"{name}_closest_gold"] = [s[1] for s in scored]
            results[f"{name}_flags"] = [", ".join(s[2]) for s in scored]
            results[f"{name}_manual_ok (y/n)"] = ""
            raw_df[f"{name}_raw"] = raw
            for i, s in enumerate(scored):
                if s[2]:
                    any_flag[i].append(name)
            for i, (a, r, s) in enumerate(zip(answers, raw, scored)):
                jsonl.append(dict(model=llm, experiment=name, checkpoint=path,
                                  id=clean_cell(test.iloc[i].get("id", i + 1)),
                                  prompt=prompts[i], output=a, raw=r, rougeL=s[0], flags=s[2],
                                  gold=refs[i]))
            n = len(scored)
            summary.append({
                "model": llm, "experiment": name,
                "description": EXPERIMENTS.get(name.split("_ep")[0], name),
                "checkpoint": path, "n": n,
                "mean_rougeL_best_gold": round(sum(s[0] for s in scored) / n, 3),
                "bad_cases (any flag)": sum(bool(s[2]) for s in scored),
                **{f"#{f}": sum(f in s[2] for s in scored) for f in
                   ("empty", "repeats_question", "degenerate_repetition", "copies_utterance",
                    "low_overlap_with_gold")},
            })
            print(f"  {summary[-1]['bad_cases (any flag)']}/{n} flagged, "
                  f"mean ROUGE-L {summary[-1]['mean_rougeL_best_gold']}", flush=True)

        results.insert(0, "flagged_in", [", ".join(f) for f in any_flag])
        bad = results[results["flagged_in"] != ""].copy()
        per_model[llm] = {"results": results, "bad cases": bad, "raw": raw_df}

        # a few bad cases in the log, so they can be read straight from the terminal
        print(f"\n--- sample bad cases for {llm} ---")
        for _, r in bad.head(5).iterrows():
            print(f"\nUtterance: {r['utterance']}\nGold: {r.get('implicature', '')}")
            for name, _ in targets:
                print(f"  {name}: {r[f'{name}_output']!r}  [{r[f'{name}_flags']}]")

    meta = {
        "test file": str(Path(args.test_xlsx).resolve()),
        "prompt template": args.prompt_template,
        "Exp 2 training file": str(Path(args.with_implies).resolve()) if args.with_implies else "",
        "Exp 3 training file": str(Path(args.without_implies).resolve()) if args.without_implies else "",
        "train_size / epochs / batch / lr": f"{args.train_size} / {args.epochs} / {args.batch_size} / {args.lr}",
        "answer cue": repr(args.answer_cue),
        "decoding": f"greedy, min_new_tokens={args.min_new_tokens}, max_new_tokens={args.max_new_tokens}; "
                    "output = first sentence of the first line, cut where the question repeats (full text in raw sheet)",
        "flags": "empty; repeats_question (anywhere in the raw text); degenerate_repetition (a 4-gram 3+ times); "
                 "copies_utterance (ROUGE-L precision vs utterance >= 0.8); "
                 f"low_overlap_with_gold (best ROUGE-L F1 vs implicature/edited/annotations < {args.low_overlap})",
    }
    xlsx = run_root / "implicature_results.xlsx"
    write_workbook(xlsx, per_model, summary, meta)
    with open(run_root / "predictions.jsonl", "w") as f:
        for row in jsonl:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"\nDone.\n  {xlsx}\n  {run_root / 'predictions.jsonl'}")
    print(f"\nTo copy it to your computer, run this ON YOUR COMPUTER:\n"
          f"  scp <user>@<server>:{xlsx.resolve()} .")


if __name__ == "__main__":
    main()
