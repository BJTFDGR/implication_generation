"""Project existing Dolma JSONL records without changing their retained values."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import argparse
import hashlib
from itertools import zip_longest
import json
import os
from pathlib import Path
import shutil
import sys
import time

RUN = Path(__file__).resolve().parent
PROJECT = RUN.parent.parent
ROOT = PROJECT / "results/dolma_v1_6_sample"
sys.path.insert(0, str(PROJECT / ".deps"))
import orjson

FIELDS = ("sentences", "conclusion_modal_keywords", "premise_assumption_keywords")


def fingerprint(path):
    s = path.stat()
    return [s.st_ino, s.st_size, s.st_mtime_ns]


def project(row):
    return {"sentences": row["sentences"],
            "conclusion_modal_keywords": row.get("conclusion_modal_keywords"),
            "premise_assumption_keywords": row["premise_assumption_keywords"]}


def stage_file(relative):
    source = ROOT / relative
    before = fingerprint(source)
    backup = RUN / "originals" / relative
    target = RUN / "staged" / relative
    backup.parent.mkdir(parents=True, exist_ok=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    if backup.exists():
        backup.unlink()
    os.link(source, backup)
    assert fingerprint(backup) == before, f"Source changed: {relative}"
    source_hash = hashlib.sha256()
    missing = 0
    with backup.open("rb") as reader, target.open("wb") as writer:
        for line in reader:
            row = orjson.loads(line)
            source_hash.update(line)
            missing += "conclusion_modal_keywords" not in row
            writer.write(orjson.dumps(project(row)) + b"\n")
    # Re-read both files and check every value, row count, and row order.
    rows = 0
    output_hash = hashlib.sha256()
    checked_source_hash = hashlib.sha256()
    with backup.open("rb") as original, target.open("rb") as output:
        for old, new in zip_longest(original, output):
            assert old is not None and new is not None, relative
            expected, actual = orjson.loads(old), orjson.loads(new)
            assert tuple(actual) == FIELDS, relative
            assert actual == project(expected), (relative, rows + 1)
            checked_source_hash.update(old)
            output_hash.update(new)
            rows += 1
    assert checked_source_hash.digest() == source_hash.digest(), relative
    assert fingerprint(backup) == before, f"Backup changed: {relative}"
    assert fingerprint(source) == before, f"Source changed: {relative}"
    shutil.copymode(backup, target)
    return {"path": relative, "source_fingerprint": before, "rows": rows,
            "missing_conclusion_modal_keywords": missing,
            "bytes_before": before[1], "bytes_after": target.stat().st_size,
            "sha256_before": source_hash.hexdigest(),
            "sha256_after": output_hash.hexdigest()}


def write_json(path, value):
    temporary = path.with_name(path.name + ".compact-fields.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["stage", "apply"])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    paths = sorted(str(p.relative_to(ROOT)) for p in ROOT.rglob("*.jsonl"))
    manifest = RUN / "manifest.json"
    if args.action == "stage":
        previous = json.loads(manifest.read_text()) if manifest.exists() else []
        retained = {r["path"]: r for r in previous if r["path"] in paths
                    and fingerprint(ROOT / r["path"]) == r["source_fingerprint"]}
        pending = sorted((p for p in paths if p not in retained),
                         key=lambda p: -(ROOT / p).stat().st_size)
        infos = list(retained.values())
        last = time.monotonic()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(stage_file, p): p for p in pending}
            for future in as_completed(futures):
                infos.append(future.result())
                if time.monotonic() - last > 15:
                    print(json.dumps({"files_staged": len(infos), "total_files": len(paths)}), flush=True)
                    last = time.monotonic()
        write_json(manifest, sorted(infos, key=lambda r: r["path"]))
        print(json.dumps({"files_staged": len(infos), "rows": sum(r["rows"] for r in infos)}), flush=True)
        return

    cleanup = json.loads((PROJECT / "results/window_filter_report.json").read_text())
    # The earlier cleanup has exited; its stale status must not block this
    # independent, record-preserving schema change.
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            args = (proc / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if args and b"python" in args[0]:
            assert not any(a.rsplit(b"/", 1)[-1] in {
                b"recover_result_window_cleanup.py", b"remove_long_windows.py",
                b"finalize_window_metadata.py"} for a in args[1:]), "Cleanup restarted"
    infos = json.loads(manifest.read_text())
    assert paths == [r["path"] for r in infos], "Inventory changed; stage again"
    for info in infos:
        assert fingerprint(ROOT / info["path"]) == info["source_fingerprint"], info["path"]
    # Keep the pre-projection metadata alongside the original records.
    metadata = list(ROOT.rglob("*.json"))
    for path in metadata:
        backup = RUN / "metadata_before" / path.relative_to(ROOT)
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, backup)
    for info in infos:
        path = ROOT / info["path"]
        assert fingerprint(path) == info["source_fingerprint"], info["path"]
        (RUN / "staged" / info["path"]).replace(path)
    projection = {"fields": list(FIELDS), "missing_conclusion_modal_keywords": None,
                  "backup_directory": str(RUN / "originals"),
                  "report": str(ROOT / "field_projection.json"),
                  "record_order_and_retained_values_preserved": True}
    by_path = {ROOT / r["path"]: r for r in infos}
    for path in metadata:
        value = json.loads(path.read_bytes())
        if not isinstance(value, dict):
            continue
        changed = False
        if isinstance(value.get("output_sha256"), dict):
            for category in value["output_sha256"]:
                info = by_path.get(path.parent / (category + ".jsonl"))
                if info:
                    value["output_sha256"][category] = info["sha256_after"]
                    changed = True
        if path.name == "verification.json" and isinstance(value.get("categories"), list):
            for category in value["categories"]:
                info = by_path.get(path.parent / (category["category"] + ".jsonl"))
                if info and "sha256" in category:
                    category["sha256"] = info["sha256_after"]
                    changed = True
        if path.name in {"config.json", "summary.json", "progress.json", "verification.json"}:
            value["field_projection"] = projection
            changed = True
        if changed:
            write_json(path, value)
    report = {"status": "complete", "completed_at_utc": datetime.now(timezone.utc).isoformat(),
              **projection, "files": len(infos), "records_including_copies": sum(r["rows"] for r in infos),
              "nulls_added": sum(r["missing_conclusion_modal_keywords"] for r in infos),
              "bytes_before": sum(r["bytes_before"] for r in infos),
              "bytes_after": sum(r["bytes_after"] for r in infos),
              "prior_window_cleanup_status": cleanup.get("status"),
              "prior_window_cleanup_metadata_note": "Historical cleanup metadata is retained; this operation only verifies field projection.",
              "manifest": str(manifest),
              "verification": "Every staged row compared with the original, including order and all retained values"}
    write_json(ROOT / "field_projection.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
