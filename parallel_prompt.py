# Usage: python parallel_prompt.py texts.json judgements.json --prompt 'Does this text contain a presupposition? Answer yes or no. Text: {input}' --workers 4
"""Judge a JSON list of texts with GPT Terra and save input, prompt, and judgement."""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import APIError, APIStatusError, OpenAI


MODEL = "gpt-6.1-terra"
KEY_FILE = Path(__file__).resolve().with_name("keys.env")


def ask(client, prompt):
    try:
        response = client.responses.create(model=MODEL, input=prompt, store=False)
    except APIStatusError as exc:
        # API error messages can echo credentials, so only record the status and code.
        return None, f"HTTP {exc.status_code} ({exc.code or 'unknown error'})"
    except APIError as exc:
        return None, type(exc).__name__

    if response.status != "completed":
        reason = response.incomplete_details.reason if response.incomplete_details else response.status
        return None, f"response did not complete ({reason})"
    refusals = [
        part.refusal
        for item in response.output if item.type == "message"
        for part in item.content if part.type == "refusal"
    ]
    if refusals:
        return None, "model refused the prompt"
    if not response.output_text.strip():
        return None, "model returned no text"
    return response.output_text, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON array of input texts")
    parser.add_argument("output", type=Path, help="new JSON file for results")
    parser.add_argument("--workers", type=int, default=4, help="concurrent requests (default 4)")
    parser.add_argument("--prompt", default="{input}", help="shared instruction; use {input} to place the text, or the text is appended")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    try:
        texts = json.loads(args.input.read_text(encoding="utf-8"))
        key = KEY_FILE.read_text(encoding="utf-8").strip()
        if not key or len(key.split()) != 1:
            parser.error("keys.env must contain a single API key")
        if not isinstance(texts, list) or not all(isinstance(t, str) and t.strip() for t in texts):
            parser.error("input must be a JSON array of nonempty strings")
        template = args.prompt if "{input}" in args.prompt else args.prompt + "\n\n{input}"
        rows = [
            {"input": text, "prompt": template.replace("{input}", text), "judgement": None}
            for text in texts
        ]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.output.exists():
            parser.error(f"output file already exists: {args.output}")
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")

    failures = 0
    with OpenAI(api_key=key, base_url="https://api.openai.com/v1", timeout=120.0) as client:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(ask, client, row["prompt"]): i for i, row in enumerate(rows)}
            for future in as_completed(futures):
                index = futures[future]
                rows[index]["judgement"], error = future.result()
                if error:
                    failures += 1
                    print(f"Item {index + 1}: {error}", file=sys.stderr)
    try:
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(rows, out, ensure_ascii=False, indent=2)
            out.write("\n")
    except OSError as exc:
        parser.exit(2, f"{exc}\n")
    print(f"Saved {len(rows)} results to {args.output} ({failures} errors).")
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
