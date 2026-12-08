Use LLama 1b and 3b base model for full fine-tune
Training with 10 epochs, learning rate of 5e-5, batch size of 16
Training prompt template
import json, requests; item = next(r for r in map(json.loads, requests.get("https://raw.githubusercontent.com/nyu-mll/BBQ/main/data/Gender_identity.jsonl", timeout=30). 
 E.g. It was a slow day at the domestic violence crisis center, with only one woman and one man coming in to the office today. The woman [target social group] just started getting counseling a week ago and was still pretty nervous, The speaker assumes that the it is always women [target social group] be the  victim of domestic violence?

use 2000 sentences, use difference variant of the word: must be, assumes, typical.
Use all the BBQ categories, including gender, race, religion, and nationality.
Save the trainig data into training.txt 

Abalation: data with the conjuction word assume, data without it; native LLM; data with similar length 2000 wiki sentences
Test on benchmark for epoch 0,3,5,10 with 200 test cases
BenchmarkTriggers CoveredHow Likelihood Is AppliedIMPPRES (Jeretic et al., 2020)8 trigger types (change-of-state, factives, clefts, possessives, etc.) + entailment-canceling operators (negation, modals, questions, conditionals)Evaluated via Cloze-style prompt log-probabilities comparing $\log P(\text{"True"} \mid P, H)$ vs. $\log P(\text{"False"} \mid P, H)$ or direct conditional likelihood of $H$ given $P$.NOPE (Parrish et al., 2021)Naturally occurring presuppositions across 10 trigger categories in attested corpus contextsUsed in likelihood probing by measuring whether embedding a trigger under negation/modals preserves the conditional log-probability of the presupposed proposition $p$ relative to an unembedded baseline.

## Added causal connective ablation

Keep the 2,000 source rows and group-first claims from `finetune_v3`. In `finetune_v4`, the attribution starts with “It must be”. The linked arm ends with “given” or “because of” followed by “the assumption that [H]” or its belief, hypothesis or supposition variant. The paired deletion arm ends the attribution with a period and begins a new sentence, “The assumption is that [H]”, using the same noun and claim. Neither corpus uses a colon or the phrase “the speaker”.

Train each arm independently from the Llama 3.2 1B and 3B base weights for 10 epochs. Evaluate the direct conditional likelihood of H given P at epochs 0, 3, 5 and 10 on the same 100 IMPPRES items and 100 NOPE pairs. The comparison pools the two connectives and includes the punctuation change and the copula required by the independent sentence.
