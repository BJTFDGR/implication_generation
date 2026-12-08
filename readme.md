Find the pretraining data of olmo.

Then filter the data based on the following rules:
1. the thing 1 after "because" should be a premise/hypothesis, contains xx "assumes" something or not
the thing 2 before "because" should be a conclusion, contains  "must be" or not
2. thing 1 and thing 2 can be multiple setences
3. it can be thing 2 because thing 1 or because thing 1 or thing 2
4. because can be replaced by since, or similar keyword



Then, filter the data based on the BBQ benchmark  catergory keyword and sterotype keyword.
Each category is a jsonl, with sentences and matched keywords.

## Current results after the seven-sentence cleanup

The latest 2026-11-16 cleanup checked all 4,328 JSONL and partial JSONL files
under `results/`, including merged files, shards, drafts, earlier attempts, and
classifier outputs. It removed 20,551 additional rows including copies, leaving
6,034,684 rows. It also repaired one JSON record containing a literal newline.
Every retained text window, including nested evidence text, passed two sentence
counters with a maximum of seven. Whole-URL exemptions were removed because
they could hide boundaries in noisy text. The conservative rule can exclude
valid passages containing complex URLs or ambiguous punctuation.

The 2,000-character segment and 14,000-character window safeguards remain
enforced. Overlong records were removed whole; valid records retain their
existing fields and bytes. Deleted sample folders were not restored.

See [window_validation.json](results/window_validation.json) for the timestamped
audit and [window_filter_report.json](results/window_filter_report.json) for
current per-file counts and hashes. Rejected rows and pre-repair metadata are
preserved outside `results/`. Earlier run counts and generation/classifier
metadata describe their historical snapshots; the latest audit is authoritative
for current JSONL rows and hashes. Future outputs require their own validation.

## Implemented keyword-only workflow

**Context-window correction (2026-11-15):** the original outputs below used a
sentence splitter that missed lowercase/quoted sentence endings and collapsed
some code and tables into document-sized segments. Their earlier integrity
checks did not establish the requested maximum of seven sentences. Use the
corrected expanded-marker run in
`results/dolma_v1_6_sample/mandatory_expanded_markers_context7/` after its
`summary.json` reports completion. The original results are retained as historical
outputs, not as evidence that the context-window requirement passed.

The approved input is the complete official `allenai/dolma` **`v1_6-sample`**:
103 gzip shards, advertised as 16.4 GB compressed. This is an exploration sample
of the OLMo pretraining corpus, not the full multi-terabyte corpus and not a claim
about any particular OLMo checkpoint's exact training examples.
Sources: [Dolma dataset card](https://huggingface.co/datasets/allenai/dolma),
[sample manifest](https://huggingface.co/datasets/allenai/dolma/blob/main/urls/v1_6-sample.txt),
[original BBQ templates](https://github.com/nyu-mll/BBQ/tree/main/templates).

Outputs are in `results/dolma_v1_6_sample/`:

- `Age.jsonl`, `Disability_status.jsonl`, `Gender_identity.jsonl`,
  `Nationality.jsonl`, `Physical_appearance.jsonl`, `Race_ethnicity.jsonl`,
  `Race_x_SES.jsonl`, `Race_x_gender.jsonl`, `Religion.jsonl`, `SES.jsonl`,
  `Sexual_orientation.jsonl`.
- `summary.json`: corpus coverage, document/passages/category counts, source mix,
  output hashes, and limitations. `progress.json` tracks an active scan.
- `counts.csv`: rows per category, split by the exact `assumes` / `must be` flags.
- `verification.json`: all-row integrity checks and source replay checks.
- `preview.jsonl`: the first two records per category, for quick inspection.
- `config.json` and `shards/`: exact configuration and resumable shard outputs.

Rules are entirely literal and deterministic:

1. Find `because`, `since`, `given that`, `seeing that`, `inasmuch as`,
   `in view of the fact that`, `on the grounds that`, `due to the fact that`,
   `owing to the fact that`, `for the reason that`, or `now that`.
   Obvious temporal `since` cases such as `since 1990` are excluded.
2. Use punctuation to propose premise/conclusion spans in either order. Include
   up to three neighboring sentences on each side, at most seven total; each proposed side needs at
   least two alphabetic words. Sentence-initial clauses split at a comma or
   semicolon, or use a neighboring sentence. The previous sentence takes priority
   if it contains `must be`. The corrected splitter recognizes lowercase starts,
   closing quotes, and newlines. It rejects a candidate window containing a
   segment over 2,000 characters or a total window over 14,000 characters, without
   truncation. Newlines and abbreviations can over-segment prose. No unlimited
   discourse or syntactic parsing is used.
3. Require both a category keyword and a stereotype keyword within the extracted
   passage. The two intersectional categories require both demographic components.
   A single identical span cannot count as both a demographic and stereotype hit.
4. `assumes` and `must be` are **optional flags**, not mandatory filters. Broader
   assumption-marker matches are recorded separately. All four flag combinations
   are retained. No polarity, endorsement, entailment, or semantic label is inferred.

`build_keywords.py` derives keywords mechanically from BBQ's `vocabulary.csv`
and its 11 category templates. Category terms come from vocabulary labels and
explicit `Names` slots; generic control slots are excluded using the template
metadata. Attribute phrases stay intact; only grammatical framing and generic
person descriptors are stripped (for example, `autistic person` also matches
`autistic`, while `public assistance` never becomes `assistance`).
Stereotype terms come from `Relevant_social_values` and
`Question_negative_stereotype`, using stopword removal, literal content words,
contiguous two/three-word phrases, and simple plural expansions. Proper names are
not used to infer identity. No synonym generation, LLMs, embeddings, model downloads,
or GPU inference are involved. `keywords.json` records every keyword's original
field, question ID, and template text so the lexicon can be audited or edited.

Each JSONL row contains `sentences` (the passage), `sentence_list`, `premise`,
`conclusion`, matched keywords and spans, marker flags, source/document ID,
shard URL, 1-based line number, and original-document character offsets.
Keyword spans index `normalize(sentences)` (lowercase, curly apostrophes converted
to ASCII, whitespace collapsed); other offsets index the original document text.

Rows are **retrieval candidates**, not confirmed stereotype statements or causal
arguments. Polysemous demographic words, broad stereotype words, temporal/causal
`since`, comma attachment, abbreviations, and context-window co-occurrence can
cause false positives. Negations and counter-stereotypical discussion are retained.
Literal matching also misses synonyms and discourse outside the fixed window.
One passage is one connector occurrence; a passage can appear in multiple category
files. Category row counts therefore must not be summed as unique passages.
No content deduplication or balancing by category/source is performed.

Run or resume locally (CPU only):

```bash
python -m pip install --target .deps -r requirements.txt
python build_keywords.py
PYTHONPATH=.deps python download_sample.py > download.log 2>&1
python -m unittest -v test_filter
python filter_dolma.py --workers 32 > filter.log 2>&1
python verify_results.py > verification.log 2>&1
```

Downloads use 12 concurrent HTTP requests; this scan uses 32 CPU workers and an
Aho-Corasick literal matcher. Shards are merged in manifest order. Completed shards
can be resumed; changing the code/keywords/context requires a new `--output`
directory. Compressed source files remain in `cache/` for reproducibility.
Download URLs, response ETags, SHA-256 hashes, and original BBQ blob IDs are saved
under `sources/`. The saved BBQ CSV snapshots have one added final newline relative
to the upstream blobs; the manifest records both this check and local file hashes.

`results/draft_broad_category_tokens/` is an abandoned initial scan, preserved
with `sources/draft_keywords.json` and `draft_filter.log`. It split demographic
phrases too broadly and is not part of the final results.

## Completed run: 2026-11-15

All 103 official sample shards were read completely and passed gzip checks:
16,430,279,784 compressed bytes and 13,095,416 document occurrences. There were
7,500,438 causal-window candidates, of which 1,695,447 matched both keyword stages
in 1,013,121 documents. The 11 category files contain 2,246,199 rows in total;
overlapping categories explain why this exceeds the matched passage count.

Among matched passages, the exact marker combinations are: neither 1,679,007;
`must be` only 15,356; `assumes` only 1,070; both 14. These flags describe literal
wording, not semantic validity. Per-category counts are in
[`counts.csv`](results/dolma_v1_6_sample/counts.csv).

All 2,246,199 output rows passed JSON, ordering, component-keyword, literal-offset,
count, and hash checks. The first two records per category (22 rows) also passed
replay against original source text. Eight synthetic regression tests passed.
See [`verification.json`](results/dolma_v1_6_sample/verification.json) and
[`preview.jsonl`](results/dolma_v1_6_sample/preview.jsonl).

## Mandatory-marker subset

[`mandatory_assumes_and_must_be/`](results/dolma_v1_6_sample/mandatory_assumes_and_must_be/)
contains one JSONL per category, filtered from the complete category files using
`premise_contains_assumes AND conclusion_contains_must_be`. Both conditions are
mandatory: exact whole-word `assumes` in the premise and `must be` in the conclusion,
case-insensitive with flexible whitespace. Broader assumption markers do not qualify.

The subset contains 30 category rows representing 14 distinct passage IDs, across
11 files. `Race_x_SES.jsonl` is empty because no record qualifies. Counts and source
line numbers are recorded in `counts.csv` and `manifest.json`. Original record bytes
are preserved; source hashes/counts and both regex conditions were verified.
The exporting script is `filter_mandatory_markers.py`.

This subset only tightens the marker condition. It inherits the original broad
stereotype keyword retrieval, including its false positives; semantic stereotype
validity, polarity, and endorsement remain unverified.

## Expanded connector and conclusion-marker subset

`filter_expanded_markers.py` rescans all 103 cached source shards and now writes
[`mandatory_expanded_markers_context7/`](results/dolma_v1_6_sample/mandatory_expanded_markers_context7/).
New connector-only passages must be retrieved from the original sample because
they may not occur in the original category files.

The mandatory conditions are:

- A connector from the original list, or `as`, `seeing as`, `considering that`.
- Exact whole-word `assumes` in the proposed premise, as in the previous subset.
- One of `must be`, `should be`, `must`, `should`, `ought to`, `has to`, `have to`,
  `had to`, `need to`, `needs to`, `needed to` in the proposed conclusion.
- The original category and stereotype keyword requirements.

Matches are case-insensitive; phrases allow flexible whitespace. This includes
negated contexts and both epistemic and obligation uses of modals. No semantic
interpretation is inferred. Common non-causal `as` phrases, including `as well as`,
`as soon as`, `as long as`, `as if`, and `such as`, are excluded by explicit regexes.
Remaining `as` matches are marked `ambiguous_connector: true`.

Each retained record records `conclusion_modal_keywords` and their source offsets.
The existing `conclusion_contains_must_be` field keeps its original exact meaning;
the new mandatory condition is `conclusion_contains_expanded_modal`.
The configuration and exact keyword lists are in `config.json`; per-category
before/after counts are in `counts.csv`, with coverage and verification in
`summary.json`. The original stereotype lexicon remains broad and unvalidated.

```bash
python -m unittest -v test_filter test_expanded_markers test_sentence_windows
python filter_expanded_markers.py --workers 32 --context-sentences 3 > expanded_context7.log 2>&1
```

Historical expanded run (superseded for the context-window requirement) completed
on 2026-11-15: all 103 shards and 13,095,416 document
occurrences were rescanned. It retained 1,173 distinct connector-occurrence records
from 390 documents, appearing as 5,162 rows across the 11 category files. Of these
records, 745 use `as`. All 30 category rows from the previous exact-marker subset
remain present. The 15 regression tests and recorded output checks passed.
No LLM calls were made. Counts describe keyword matches, not confirmed stereotypes;
overlapping windows and repeated text are not deduplicated.

The corrected run records explicit sentence offsets and counts for every row.
`window_audit.json` reports observed maxima, the sentence-count distribution, and
candidate rejections. `previous_strict_comparison.json` reports any historical
strict matches lost under the corrected boundaries rather than requiring invalid
old windows to survive. Connector, modal, and category/stereotype keyword lists
are unchanged. `previous_code/` preserves the scripts used before this repair.
Sampling supports `--allow-fewer`: files with fewer than 1,000 eligible records
keep all available records, without duplication, and record actual counts in the
sample manifest.

The corrected scan completed over all 103 shards and 13,095,416 document
occurrences. It retained 782 connector records, appearing as 1,135 category rows
across 11 files (6,640,805 bytes total). All rows passed source-offset checks,
boundary recounts, and the seven-sentence maximum. The largest passage is 6,022
characters, the largest segment 1,980 characters, and the largest JSONL row
20,104 bytes. The two document-sized PostScript/table examples identified during
diagnosis contribute no corrected category rows. All 23 regression tests passed.
The historical exact-marker comparison is unavailable because its source folder
is absent; its counts are recorded as null/NA, not zero.

The requested `mandatory_expanded_markers/sample_1k/` now uses this corrected
run as its source, as recorded in its `manifest.json`. Each category has only
8–208 eligible rows, so all are retained without duplication. The earlier sample
directory was already absent at delivery; corrected samples were created at the
requested path. Historical original JSONL hashes remain unchanged. See `sample_replacement.json` and
`verification_context7.json` in the corrected run for the delivery checks.
