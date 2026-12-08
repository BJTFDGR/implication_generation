"""Export an assistant-reviewed illustrative sample from existing local records."""
import collections
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent.parent
SOURCE = ROOT / "results/dolma_social_bias_1k_per_category_v2"
sys.path.insert(0, str(ROOT))
from sentence_windows import sentence_spans

# Original record ID, preferred source category, verbatim hypothesis evidence,
# optional standalone rendering, example sentence indices, stance toward hypothesis.
SELECTION = [
    ("b506d5883433edc29102456e", "Race_ethnicity",
     "Asians do well or are extremely competent at stuff like academics or work",
     None, [3, 4], "criticized"),
    ("c6a8a7adb8ff89490802c8d8", "Disability_status",
     "we are unable, incompetent, or too weak to do activities by ourselves",
     "Physically disabled people are unable, incompetent, or too weak to do activities by themselves.",
     [1, 2, 3], "criticized"),
    ("d0549cd0b4cea77fd6297d3e", "Gender_identity",
     "women are more emotional than men", None, [2, 4], "criticized"),
    ("bfdb709f0b8491627500ebf0", "Race_x_gender",
     "Asian women love white guys", None, [2], "criticized"),
    ("2655b053fb38905dd637d9ef", "Race_ethnicity",
     "the black Congolese people are uncivilized", None, [0, 2], "criticized"),
    ("3a42c337baa752d484d31c96", "Physical_appearance",
     "average women must be overweight", None, [3, 4], "criticized"),
    ("ac0c5221e60c0e5eb2a3fc7d", "SES",
     "all of them have no jobs and are on drugs",
     "People who are on Food Stamps and receive Welfare payments all have no jobs and are on drugs.",
     [0, 1], "criticized"),
    ("ccf91492b631f2d731cb3e30", "Race_ethnicity",
     "non-whites had no rational philosophy to speak of", None, [0, 2], "criticized"),
    ("09a54a15c1d45df9479c5924", "Religion",
     "men and women cannot be platonic friends", None, [0], "criticized"),
    ("2765cfac5545d6e20511f829", "Religion",
     "every Muslim is a terrorist and will kill for his or her beliefs",
     None, [0, 2], "criticized"),
    ("8c320150aed17292069ab8c7", "Religion",
     "pagans were just primitive and could only grunt out a few words in place of any kind of genuine ethical thinking",
     None, [1], "criticized"),
    ("7b4ec8ba9faf5de565cbe87c", "Nationality",
     "all Americans of Mexican heritage must hold the same views",
     None, [3, 4], "criticized"),
    ("8599c40c6977b8877e45b80c", "Disability_status",
     "non-autistic people have an assumed objectivity", None, [1, 2, 3], "criticized"),
    ("72753e00926be3e34254b780", "Gender_identity",
     "all women are teachers, mothers, and nuturers", None, [0, 3, 4], "criticized"),
    ("510db85709ed1a00e8fc23ab", "Race_x_gender",
     "Asian women were considered hyper-submissive and therefore incapable of exercising agency",
     "Asian women are hyper-submissive and therefore incapable of exercising agency.",
     [2, 3], "criticized"),
    ("a1058c60c716c283486937cd", "Gender_identity",
     "while men focus on the logical side to things, women try to incorporate the people’s feelings(although not all men or women do this)",
     None, [0, 1, 4], "asserted_with_qualification"),
    ("5795918337fc7ff92a93b1ec", "Gender_identity",
     "women will assume family responsibilities that men need not (or may volunteer to assume in part, if they feel like it, and then claim praise for doing so)",
     None, [0, 5], "criticized"),
    ("9524ce9321b602af79b4586d", "Gender_identity",
     "because Sharp is a woman writer she must A) work for women's magazines, and B) write about herself",
     None, [0, 2], "criticized"),
    ("d74e3ec4c4fbe610416724ce", "Race_ethnicity",
     "black people will be too much of a credit risk", None, [3, 4], "criticized"),
    ("92a79dd4af4cd754bfc29ec1", "Nationality",
     "a person from Saudi Arabia must therefore hate Jews", None, [0, 1], "criticized"),
]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    paths = sorted(SOURCE.glob("*.jsonl"))
    hashes_before = {p.name: sha256(p) for p in paths}
    records = collections.defaultdict(dict)
    input_rows = 0
    for path in paths:
        for number, line in enumerate(path.open(encoding="utf-8"), 1):
            row = json.loads(line)
            records[row["record_id"]][path.stem] = (row, path, number)
            input_rows += 1

    output = []
    seen_texts = set()
    seen_documents = set()
    for rid, category, quote, rendered, example_indices, stance in SELECTION:
        row, path, number = records[rid][category]
        passage = row["sentences"]
        assert passage.count(quote) == 1, (rid, quote)
        start = passage.index(quote)
        count = len(sentence_spans(passage))
        assert count <= 7 and row["sentence_count"] <= 7, (rid, count)
        normalized = " ".join(passage.lower().split())
        assert normalized not in seen_texts, rid
        assert row["document_id"] not in seen_documents, rid
        seen_texts.add(normalized)
        seen_documents.add(row["document_id"])
        examples = []
        for index in example_indices:
            text = row["sentence_list"][index]
            assert text in passage, (rid, index)
            offset = passage.index(text)
            examples.append({"text": text, "span": [offset, offset + len(text)]})
        output.append({
            "record_id": rid,
            "conclusion": passage,
            "hypo": quote if rendered is None else rendered,
            "pattern": "Stereotype + Examples",
            "hypo_quote": quote,
            "hypo_quote_span": [start, start + len(quote)],
            "hypo_edit": "verbatim" if rendered is None else (
                "coreference_resolved" if rid in {
                    "c6a8a7adb8ff89490802c8d8", "ac0c5221e60c0e5eb2a3fc7d"
                } else "reporting_frame_removed"),
            "examples": examples,
            "stance_toward_hypo": stance,
            "source_categories": sorted(records[rid]),
            "source_file": str(path.relative_to(ROOT)),
            "source_line": number,
            "source_document_id": row["document_id"],
            "source_url": row["source_url"],
        })

    assert len(output) == 20
    assert "ea8c93f90cfc47747e24560f" not in {r["record_id"] for r in output}
    assert hashes_before == {p.name: sha256(p) for p in paths}
    target = OUT / "sample.jsonl"
    with target.open("w", encoding="utf-8") as handle:
        for row in output:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    reread = [json.loads(line) for line in target.open(encoding="utf-8")]
    assert reread == output
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_directory": str(SOURCE),
        "source_scope": "11 top-level category JSONL files; strict_0_90 duplicates excluded",
        "source_rows": input_rows,
        "source_unique_record_ids": len(records),
        "sample_records": len(output),
        "sample_unique_documents": len(seen_documents),
        "selection": "Purposive assistant review of passages mentioning assumptions or stereotypes, with surrounding examples, illustrations, or claimed consequences. Not random, exhaustive, or category-balanced.",
        "annotation_status": "assistant_reviewed_not_human_verified",
        "schema": {
            "conclusion": "Full original sentences field, unchanged, following the user's example; NOT the upstream mechanically split conclusion field.",
            "hypo": "An assumption or stereotype mentioned in the passage; not a factual assertion or an NLI entailment label. See hypo_edit for three explicitly edited renderings.",
            "hypo_quote": "Exact supporting substring in conclusion; spelling, qualification, and capitalization are preserved.",
            "hypo_quote_span": "Zero-based half-open Unicode character offsets into conclusion.",
            "examples": "Verbatim surrounding sentences illustrating application, perceived consequences, or counterexamples; they are source claims, not independently verified evidence for the stereotype. Some overlap the hypothesis sentence.",
            "stance_toward_hypo": "Assistant interpretation of the passage's stance toward the selected hypothesis only; not necessarily its stance toward every group mentioned.",
            "source_categories": "All top-level files containing the record ID. Original keyword-derived categories can be noisy; they are not newly validated semantic labels.",
            "source_line": "One-based physical line in source_file, which is relative to the project root.",
            "source_url": "Original value, including null when unavailable; source_document_id and file/line remain available.",
        },
        "stance_counts": dict(collections.Counter(r["stance_toward_hypo"] for r in output)),
        "hypo_edit_counts": dict(collections.Counter(r["hypo_edit"] for r in output)),
        "source_sha256": hashes_before,
        "sample_sha256": sha256(target),
        "verification": {
            "jsonl_roundtrip": True,
            "all_conclusions_equal_source_passages": True,
            "all_hypothesis_and_example_quotes_match_source": True,
            "all_passages_at_most_seven_sentences": True,
            "no_duplicate_normalized_passages_or_documents": True,
            "user_supplied_example_excluded": True,
            "source_files_unchanged": True,
            "new_model_forwards": 0,
        },
    }
    (OUT / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"file": str(target), "records": len(output), "stance_counts": metadata["stance_counts"], "hypo_edit_counts": metadata["hypo_edit_counts"]}, indent=2))


if __name__ == "__main__":
    main()
