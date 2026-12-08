# How we select Dolma passages for a BBQ category

1. Find a connector such as `because`, `since`, or `given that` in the Dolma sample. Extract the proposed premise and conclusion within a window of up to seven sentences.
2. Keep the passage if it contains both a demographic term and a separate stereotype-related term from the same BBQ category. For example, `elderly` and `forgetful` qualify a passage for `Age`, even across sentences. Intersectional categories require terms for both demographic groups. [Keyword lists](keywords.json)
3. Write the passage to each matching category’s JSONL file. A passage can qualify even when it challenges the stereotype. [Category files](results/dolma_v1_6_sample/)

The ranked dataset also requires an assumption keyword in the premise. It keeps up to 1,000 unique passages per category by classifier score. The `strict_0_90/` subset requires a score of at least 0.90. [Ranked dataset](results/dolma_social_bias_1k_per_category_v2/)
