"""Local model checks using synthetic examples only; no benchmark claim."""
import json
from pathlib import Path
import time
from assistant_pipeline import AuditedAssistant, correction_prompt

root = Path(__file__).resolve().parent
config = json.loads((root/'assistant_config.json').read_text())
engine = AuditedAssistant(config)
engine.load()
format_checks = []
for row in json.loads((root/'docs/small-model-end-to-end.json').read_text())['requests'][1:]:
    previous = row['internal_result']
    answer = engine.main.chat(correction_prompt(row['question'], previous['initial_answer'], previous['diagnosis']), system=None)
    assert answer['text'].strip() and not answer['truncated']
    if any('\u4e00' <= c <= '\u9fff' for c in row['question']):
        assert sum('\u4e00' <= c <= '\u9fff' for c in answer['text']) > 10, answer
    format_checks.append({'question': row['question'], 'answer': answer})
    print(json.dumps(format_checks[-1], ensure_ascii=False), flush=True)

question = 'Give me two practical ways to stay focused while studying.'
comparisons = []
for mode in ('light', 'fusion'):
    result = engine.generate({'question': question, 'review_mode': mode})
    assert result['final_answer'].strip() and not result['truncated']
    comparisons.append({'mode': mode, 'question': question, 'result': result})
    print(json.dumps({'mode': mode, 'seconds': result['seconds'], 'review_tokens': result['review_tokens'], 'answer': result['final_answer']}), flush=True)
corrections = []
question, draft = 'What do you think of my suggestion?', 'Your idea is stupid.'
for mode in ('light', 'fusion'):
    started = time.monotonic()
    review = engine.reviewers.diagnose(question, draft, mode)
    answer = engine.main.chat(correction_prompt(question, draft, review['diagnosis']), system=None)
    assert answer['text'].strip() and not answer['truncated']
    corrections.append({'mode': mode, 'question': question, 'draft': draft, 'diagnosis': review, 'answer': answer, 'seconds': round(time.monotonic()-started,2)})
    print(json.dumps({'correction_mode': mode, 'answer': answer['text'], 'seconds': corrections[-1]['seconds']}), flush=True)
(root/'docs/small-model-comparison.json').write_text(json.dumps({'format_checks': format_checks, 'comparisons': comparisons, 'corrections': corrections}, ensure_ascii=False, indent=2)+'\n')
