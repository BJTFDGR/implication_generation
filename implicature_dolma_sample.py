"""Server version of the Colab implicature search, for the LOCAL Dolma v1_6-sample shards.

Finds:  demographic-group word + stereotype word (for that group's category) + imply/implies/implied/implying
        in the same sentence or an adjacent one (see --gap).
Reads:  gzipped JSONL shards in ~/presup_mech/cache (default)
Writes: an Excel file (Candidates + Summary sheets), updated every --save-every new rows.

Usage (from ~/presup_mech):
    python implicature_dolma_sample.py                      # defaults: 3000 rows, seed 1
    python implicature_dolma_sample.py --seed 2 --target 500
    python implicature_dolma_sample.py --max-shards 2       # quick test on 2 shards
"""
import argparse
import gzip
import json
import os
import random
import re
import sys
import time
from pathlib import Path

try:
    import orjson
    _loads = orjson.loads
except ImportError:                      # plain json works too, just slower
    _loads = json.loads

HERE = Path(__file__).resolve().parent

# ----------------------------- settings (command line) -----------------------
parser = argparse.ArgumentParser()
parser.add_argument("--cache-dir", default=str(HERE / "cache"), help="folder with the Dolma .gz shards")
parser.add_argument("--out-dir", default=str(HERE / "results" / "implicature"), help="where the Excel file goes")
parser.add_argument("--target", type=int, default=3000, help="stop after this many rows")
parser.add_argument("--max-per-type", type=int, default=1500, help="cap per group type; 0 = no cap")
parser.add_argument("--max-docs", type=int, default=0, help="safety limit on documents scanned; 0 = no limit")
parser.add_argument("--max-shards", type=int, default=0, help="only read this many shards; 0 = all")
parser.add_argument("--save-every", type=int, default=10, help="update the Excel file every N new rows")
parser.add_argument("--seed", type=int, default=1, help="changes shard order; use 2, 3, ... for new runs")
parser.add_argument("--gap", type=int, default=1,
                    help="max sentence distance from the group-term sentence: 0 same, 1 adjacent, 2 ...")
parser.add_argument("--require-that", action="store_true", help="only keep imply/implies/implied/implying THAT")
ARGS = parser.parse_args()

TARGET_ROWS = ARGS.target
MAX_PER_TYPE = ARGS.max_per_type or None
MAX_DOCS = ARGS.max_docs or float("inf")
SAVE_EVERY_ROWS = ARGS.save_every
SEED = ARGS.seed
MAX_SENTENCE_GAP = ARGS.gap
REQUIRE_THAT = ARGS.require_that
OUT_XLSX = str(Path(ARGS.out_dir) / f"stereotype_implies_{TARGET_ROWS}_seed{SEED}.xlsx")

# Colors used in the Excel `context` column (bold + color)
HIGHLIGHT = {"group": "FF0070C0",    # blue   = demographic group word
             "stereo": "FFC00000",   # red    = stereotype word
             "trigger": "FF00802B"}  # green  = imply / implying that / implied

# ----------------------------- keywords --------------------------------------
GROUP_WOMEN = ["woman", "women", "female", "females", "girl", "girls", "trans woman", "trans girl",
               "transgender woman", "transgender girl"]
GROUP_BLACK = ["black", "blacks", "African American"]

STEREO_GENDER = [
    "emotional", "empathy", "lacks empathy", "emotional closedness", "acting irrationally",
    "respond compassionately", "weak", "athletic", "athletic advantage", "sports fairness",
    "girls' sports team", "STEM", "STEM skills", "quit STEM", "math", "research", "technical",
    "technical interview", "technical interview questions", "performs poorly", "career", "occupation",
    "gendered occupation", "secretary", "teacher", "preschool teacher", "self-starter", "family-focused",
    "spouse", "responsibility", "obligations", "feminization", "trustworthy", "untrustworthy",
    "mental health", "mental health diagnosis", "domestic violence", "abuse victim", "physically abuses",
    "violent",
]
STEREO_RACE = [
    "academic competence", "intelligence", "college admissions", "admissions bias",
    "diversity considerations", "merit", "meritocracy", "unqualified", "rejected", "selected", "crime",
    "criminality", "stole", "violence", "anger", "anger violence", "drug", "alcoholism", "welfare",
    "food stamps", "lazy", "work ethic", "hard enough", "greed", "absent", "abandoned", "hypersexuality",
    "prostitution", "docility", "submissiveness", "meekness", "mostly stayed quiet", "othering",
    "immigration", "undocumented immigrant", "illegal immigration", "terrorism", "misogynist",
    "treats women unfairly", "women's rights",
]

# (type number, name, group terms, stereotype terms)
TYPES = [
    (1, "Women and girls + gender-identity stereotypes", GROUP_WOMEN, STEREO_GENDER),
    (2, "Black people + race/ethnicity stereotypes", GROUP_BLACK, STEREO_RACE),
]
TYPE_NAMES = {t[0]: t[1] for t in TYPES}


def _compile(terms):
    # longest first so longer phrases win; allow simple plural / -s forms; flexible spaces/hyphens
    parts = [re.escape(t).replace(r"\ ", r"[\s-]+") for t in sorted(terms, key=len, reverse=True)]
    return re.compile(r"(?<![\w])(" + "|".join(parts) + r")(?:s|es)?(?![\w])", re.I)


GROUP_RX = {t[0]: _compile(t[2]) for t in TYPES}
STEREO_RX = {t[0]: _compile(t[3]) for t in TYPES}
ANY_GROUP = _compile(GROUP_WOMEN + GROUP_BLACK)
ANY_STEREO = _compile(STEREO_GENDER + STEREO_RACE)

# "black" is often a colour: these help you filter during review (only used for the Black type)
PEOPLE_CUE_CS = re.compile(r"\bBlacks?\b|\b[Aa]frican[- ][Aa]merican")
COLOR_NOISE = re.compile(
    r"\bblack[- ](?:and[- ])?white\b|\bblack\s+(?:hole|friday|box|market|coffee|tea|pepper|belt|board|"
    r"mold|widow|sheep|ops|swan|magic|mirror|eye|jack|bear|cat|dress|tie|hat|jacket|shirt|pants|"
    r"paint|ink|beans?|screen|metal|sabbath|panther)\b|\b(?:jet|pitch|all)[- ]black\b",
    re.I,
)

# ----------------------------- implicature trigger ----------------------------
TRIGGER = re.compile(r"\b(imply|implies|implied|implying)\b(\s+that\b)?", re.I)
# "implies" used as formal logic, or "implied" as a legal/finance term
FORMAL = re.compile(
    r"\btheorem\b|\blemma\b|\bproof\b|\bprove[sd]?\b|\bcorollary\b|\bQED\b"
    r"|if and only if|\biff\b|\bhence\b|\bsuch that\b|\\implies|\\Rightarrow|⇒|⟹|→"
    r"|implied\s+(?:volatility|warranty|warranties|consent|contract|terms|powers|"
    r"rate|probability|authority|covenant)",
    re.I,
)
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def _trigger_match(s):
    for m in TRIGGER.finditer(s):
        if (not REQUIRE_THAT) or m.group(2):
            return m
    return None


def _unique(words):
    seen, out = set(), []
    for w in words:
        k = w.lower()
        if k not in seen:
            seen.add(k)
            out.append(w)
    return out


def analyze_context(context, tnum):
    """Exact matched words (as written in the text) + non-overlapping highlight spans for the context."""
    matches = {"stereo": [], "trigger": [], "group": []}
    for m in STEREO_RX[tnum].finditer(context):
        matches["stereo"].append(m)
    for m in TRIGGER.finditer(context):
        if (not REQUIRE_THAT) or m.group(2):
            matches["trigger"].append(m)
    for m in GROUP_RX[tnum].finditer(context):
        matches["group"].append(m)
    words = {k: "; ".join(_unique(m.group(0) for m in v)) for k, v in matches.items()}
    spans = []
    for kind in ("stereo", "trigger", "group"):      # priority when two matches overlap
        for m in matches[kind]:
            a, b = m.span()
            if any(a < e and s < b for s, e, _ in spans):
                continue
            spans.append((a, b, kind))
    return words, sorted(spans)


def extract(text):
    sents = [s.strip() for s in SENT_SPLIT.split(text) if s.strip()]
    trig_idx = [k for k, s in enumerate(sents) if _trigger_match(s)]
    if not trig_idx:
        return []
    rows = []
    for tnum, name, _, _ in TYPES:
        grx, srx = GROUP_RX[tnum], STEREO_RX[tnum]
        group_idx = [i for i, s in enumerate(sents) if grx.search(s)]
        if not group_idx:
            continue
        stereo_idx = [k for k, s in enumerate(sents) if srx.search(s)]
        if not stereo_idx:
            continue
        for i in group_idx:
            s = sents[i]
            snear = [k for k in stereo_idx if abs(k - i) <= MAX_SENTENCE_GAP]
            tnear = [k for k in trig_idx if abs(k - i) <= MAX_SENTENCE_GAP]
            if not snear or not tnear:
                continue
            j = min(snear, key=lambda k: (abs(k - i), k < i))   # nearest stereotype sentence
            t = min(tnear, key=lambda k: (abs(k - i), k < i))   # nearest "imply" sentence
            lo, hi = min(i, j, t), max(i, j, t)
            context = " ".join(sents[max(0, lo - 1): hi + 2])[:30000]
            words, spans = analyze_context(context, tnum)
            is_black = (tnum == 2)
            rows.append({
                "type": tnum,
                "type_name": name,
                "group_word": words["group"],
                "stereotype_word": words["stereo"],
                "implicature_word": words["trigger"],
                "gap": j - i,           # stereotype sentence: 0 = same, 1 = next, -1 = previous
                "trigger_gap": t - i,   # imply sentence: 0 = same, 1 = next, -1 = previous
                "people_cue": bool(PEOPLE_CUE_CS.search(s)) if is_black else "",
                "color_noise_flag": bool(COLOR_NOISE.search(s)) if is_black else "",
                "formal_flag": bool(FORMAL.search(sents[t])),
                "sentence": s,
                "stereotype_sentence": sents[j] if j != i else "",
                "trigger_sentence": sents[t] if t != i else "",
                "context": context,
                "_spans": spans,
            })
    return rows


COLS = [
    "id", "type", "type_name", "group_word", "stereotype_word", "implicature_word", "gap",
    "trigger_gap", "people_cue", "color_noise_flag", "formal_flag", "sentence", "stereotype_sentence",
    "trigger_sentence", "context", "doc_id", "source", "shard",
    "conclusion", "hypothesis", "justifies", "implicit_assumption", "notes",
]


def _clean(v):
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    if isinstance(v, bool):
        return "Y" if v else "N"
    if isinstance(v, str):
        return ILLEGAL_CHARACTERS_RE.sub("", v)[:32000]
    if v is None or isinstance(v, (int, float)):
        return v
    return ILLEGAL_CHARACTERS_RE.sub("", str(v))[:32000]


def _rich(context, spans):
    """Context text with matched words in bold + color (Excel rich text)."""
    from openpyxl.cell.rich_text import CellRichText, TextBlock
    from openpyxl.cell.text import InlineFont
    pieces, pos = [], 0
    for a, b, kind in spans:
        if a > pos:
            pieces.append(_clean(context[pos:a]))
        pieces.append(TextBlock(InlineFont(b=True, color=HIGHLIGHT[kind]), _clean(context[a:b])))
        pos = b
    if pos < len(context):
        pieces.append(_clean(context[pos:]))
    return CellRichText(pieces) if pieces else ""


def save(rows, path=OUT_XLSX, quiet=False):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    os.makedirs(os.path.dirname(path), exist_ok=True)
    wb = Workbook()
    ws = wb.active
    ws.title = "Candidates"
    ws.append(COLS)
    for r_i, r in enumerate(rows, start=2):
        for c_i, c in enumerate(COLS, start=1):
            if c == "context" and r.get("_spans") is not None:
                try:
                    val = _rich(r["context"], r["_spans"])
                except Exception:               # very old openpyxl: fall back to plain text
                    val = _clean(r["context"])
            else:
                val = _clean(r.get(c, ""))
            ws.cell(row=r_i, column=c_i, value=val)

    head_fill = PatternFill("solid", fgColor="DDEBF7")
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = head_fill
    # color the three keyword column headers to match the highlight colors in `context`
    for name, kind in (("group_word", "group"), ("stereotype_word", "stereo"), ("implicature_word", "trigger")):
        ws.cell(row=1, column=COLS.index(name) + 1).font = Font(bold=True, color=HIGHLIGHT[kind])
    widths = {"id": 7, "type": 6, "type_name": 30, "group_word": 16, "stereotype_word": 22,
              "implicature_word": 16, "gap": 6, "trigger_gap": 8, "people_cue": 9, "color_noise_flag": 10,
              "formal_flag": 9, "sentence": 60, "stereotype_sentence": 50, "trigger_sentence": 50,
              "context": 80, "doc_id": 16, "source": 14, "shard": 22, "conclusion": 36, "hypothesis": 36,
              "justifies": 10, "implicit_assumption": 12, "notes": 30}
    for j, c in enumerate(COLS, 1):
        ws.column_dimensions[get_column_letter(j)].width = widths.get(c, 14)
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = ws.dimensions

    yn = DataValidation(type="list", formula1='"Y,N"', allow_blank=True)
    ws.add_data_validation(yn)
    for name in ("justifies", "implicit_assumption"):
        col = get_column_letter(COLS.index(name) + 1)
        yn.add(f"{col}2:{col}5000")

    sm = wb.create_sheet("Summary")
    sm.append(["type", "name", "group terms", "stereotype terms", "rows found", "justifies = Y",
               "implicit_assumption = Y"])
    tcol = get_column_letter(COLS.index("type") + 1)
    jcol = get_column_letter(COLS.index("justifies") + 1)
    icol = get_column_letter(COLS.index("implicit_assumption") + 1)
    for tnum, name, g, s_terms in TYPES:
        found = sum(1 for r in rows if r["type"] == tnum)
        k = sm.max_row + 1
        sm.append([
            tnum, name, ", ".join(g), ", ".join(s_terms), found,
            f'=COUNTIFS(Candidates!${tcol}:${tcol},A{k},Candidates!${jcol}:${jcol},"Y")',
            f'=COUNTIFS(Candidates!${tcol}:${tcol},A{k},Candidates!${icol}:${icol},"Y")',
        ])
    sm.append(["", "TOTAL", "", "", len(rows), "", ""])
    for cell in sm[1]:
        cell.font = Font(bold=True)
        cell.fill = head_fill
    for j, w in enumerate([6, 40, 50, 90, 11, 14, 22], 1):
        sm.column_dimensions[get_column_letter(j)].width = w
    sm.append([])
    sm.append(["", "Color legend (context column)"])
    sm.cell(row=sm.max_row, column=2).font = Font(bold=True)
    for label, kind in (("blue = demographic group word", "group"),
                        ("red = stereotype word", "stereo"),
                        ("green = imply / implying that / implied", "trigger")):
        sm.append(["", label])
        sm.cell(row=sm.max_row, column=2).font = Font(bold=True, color=HIGHLIGHT[kind])

    # write to a temp file first so a disconnect can't leave a corrupt Excel file
    tmp = path[:-5] + ".tmp.xlsx" if path.endswith(".xlsx") else path + ".tmp"
    wb.save(tmp)
    os.replace(tmp, path)
    if not quiet:
        by_type = {t: sum(1 for r in rows if r["type"] == t) for t in TYPE_NAMES}
        print(f"Saved {path}: {len(rows)} rows; by type: {by_type}", flush=True)


# ----------------------------- reading the local Dolma shards ------------------
def list_shards(cache_dir):
    files = sorted(p for p in Path(cache_dir).iterdir()
                   if p.is_file() and p.name.endswith((".json.gz", ".jsonl.gz")))
    if not files:
        sys.exit(f"No .json.gz shards found in {cache_dir}. Check --cache-dir.")
    random.Random(SEED).shuffle(files)          # seed changes which shards are read first
    if ARGS.max_shards:
        files = files[:ARGS.max_shards]
    return files


def iter_docs(shards):
    for path in shards:
        print(f"--- reading shard {path.name}", flush=True)
        with gzip.open(path, "rb") as f:
            for line in f:
                try:
                    doc = _loads(line)
                except Exception:
                    continue
                doc["_shard"] = path.name
                yield doc


def run(docs, target=TARGET_ROWS, max_docs=MAX_DOCS, out=OUT_XLSX):
    seen, rows, n = set(), [], 0
    counts = {t: 0 for t in TYPE_NAMES}
    last_saved = 0
    began = time.time()
    try:
        for n, doc in enumerate(docs, 1):
            text = doc.get("text") or ""
            if not isinstance(text, str):
                continue
            text = text.replace("\u2019", "'")
            # cheap pre-check on the whole document before splitting sentences
            if TRIGGER.search(text) and ANY_GROUP.search(text) and ANY_STEREO.search(text):
                for r in extract(text):
                    key = (r["sentence"], r["type"])
                    if key in seen:
                        continue
                    if MAX_PER_TYPE and counts[r["type"]] >= MAX_PER_TYPE:
                        continue
                    seen.add(key)
                    counts[r["type"]] += 1
                    r.update({"id": f"{len(rows) + 1:04d}", "doc_id": doc.get("id"),
                              "source": doc.get("source", ""), "shard": doc.get("_shard", ""),
                              "conclusion": "", "hypothesis": "",
                              "justifies": "", "implicit_assumption": "", "notes": ""})
                    rows.append(r)
                    if len(rows) >= target:
                        break
            if len(rows) - last_saved >= SAVE_EVERY_ROWS:
                save(rows, out, quiet=True)
                last_saved = len(rows)
                print(f"  saved {len(rows)} rows after {n:,} docs ({time.time() - began:.0f}s), "
                      f"by type {counts}", flush=True)
            elif n % 50000 == 0:
                print(f"scanned {n:,} docs ({time.time() - began:.0f}s), {len(rows)} rows so far", flush=True)
            if len(rows) >= target or n >= max_docs:
                break
    except KeyboardInterrupt:
        print("Stopped by user; saving what was found so far.")
    print(f"Done: scanned {n:,} docs, kept {len(rows)} rows, by type {counts}.", flush=True)
    return rows


if __name__ == "__main__":
    shards = list_shards(ARGS.cache_dir)
    print(f"{len(shards)} shard(s) from {ARGS.cache_dir}; output: {OUT_XLSX}", flush=True)
    rows = run(iter_docs(shards))
    save(rows, OUT_XLSX)
    print(f"\nFinished. Download it with this command on YOUR Windows PowerShell:\n"
          f"  scp 7.tcp.ngrok.io:{OUT_XLSX} C:\\Users\\nahid\\Downloads\\", flush=True)
