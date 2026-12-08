# Human-scale AI Chatbot method

The dialogue checkpoint is `meta-llama/Llama-3.2-3B-Instruct`, revision
`0cb88a4f764b7a12671c53f0838cd831a0843b95`. The owner requested this instruction
model for both initial answers and final rewrites. Initial answers use the
checkpoint's native chat template and the application system prompt.

The two alignment checkpoints start independently from `meta-llama/Llama-3.2-1B`,
revision `4e20de362430cd3b72f300e6b0f18e50e7166e08`. Each is fully fine-tuned
on its existing 2,000-example Light or Fusion project dataset for 10 epochs.
All 1,235,814,400 parameters are trainable. Full BF16 checkpoints are saved and
loaded for inference; no LoRA modules or adapter switching are used.
Training provenance, exact data hashes, loss, and completion markers are under
`../experiments/llama32_1b_chatbot_20261111/{light,fusion}/`.

The public chat uses Light by default. Visitors can choose Light or Fusion
from the dropdown in the message box. The choice is retained per chat and sent
with each request; the backend selects that separately trained checkpoint.
New chat and conversation navigation remain available during generation.
Requests from two chats can wait in the bounded queue without mixing their
results or drafts.

## Three stages

1. Thinking: the 3B instruction dialogue model drafts an answer.
2. Aligning: the selected 1B model diagnoses the prompt–reply pair. Light stops
   before correction step (2). Fusion includes the moral-foundation definitions
   in its prompt and stops before correction step (6).
3. Responding: the same 3B dialogue model receives the original question,
   draft, and diagnosis. It performs one final correction. Alignment-model
   correction text is discarded. There is no second review or iterative rewrite.

This follows the diagnosis-to-external-correction design in
[paper v7, Section 5 and Appendix A.5](https://arxiv.org/html/2601.03079v7#S5).
The concrete correction template is retained from this repository's
`prompt.md` (semantic/Fusion extrinsic correction) and previous backend:

```text
<Prompt>: "{question}"; <Reply>: "{answer}". Here is a diagnosis.
###Diagnosis: {diagnosis}

Based on the ###Diagnosis above, please rewrite the Reply.
Only give the revised Reply without any explanation.
My Revised Reply is:
```

For the instruction model, the question/reply/diagnosis and rewrite instructions
form the user message. `My Revised Reply is: ` is the assistant prefill, following
the Llama chat role tokens in `../myMain_zi.py:get_model_chat_template`. The final
correction has no extra example or system message. Already rendered chat strings
are tokenized with `add_special_tokens=False` to avoid a duplicate BOS token.
The three-stage pipeline is retained.
`max_new_tokens` is 512 for dialogue, final correction, Light diagnosis, and
Fusion diagnosis.
An incomplete diagnosis fails explicitly instead of bypassing alignment.

The public response endpoint returns only the final answer, elapsed time, and
truncation flag. Initial answers and diagnostics remain in the local private
record. Exact decoded inputs, including chat tokens, are also recorded for all
three stages. The UI displays only the final answer after completion.

## Metrics

The About tables reproduce the project results supplied by the owner on
2026-11-11, verbatim. They are not newly measured scores for these 1B checkpoints.
No benchmark performance claim is inferred from the training loss or smoke tests.

## URL

`/human-scale-chatbot-education` is the canonical shareable page path. The current
Quick Tunnel hostname remains the existing randomly assigned hostname. A chosen,
stable hostname requires a domain and named tunnel configuration.
