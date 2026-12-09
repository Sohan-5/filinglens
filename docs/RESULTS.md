# Results

Latest logged run: `2026-12-09T00:53:20+00:00` · commit `5ede7a2` · 150 questions · generator `extractive` · prompt `answer_v1` (76700dc866).
Every number here is copied from `evals/runs/log.jsonl` by `filinglens eval`; do not edit by hand.

## Retrieval ablation

| Mode | Recall@5 | Recall@10 | MRR | p50 ms | p95 ms |
|---|---|---|---|---|---|
| bm25 | 0.638 | 0.742 | 0.541 | 2 | 2 |
| dense | 0.658 | 0.792 | 0.584 | 4 | 6 |
| hybrid | 0.750 | 0.877 | 0.679 | 6 | 10 |
| hybrid_rerank | 0.754 | 0.896 | 0.632 | 1207 | 1394 |

Recall@k counts a question's gold group as found when any passage stating the gold figure is in the top k.

## End-to-end answers

| Metric | Value |
|---|---|
| answer_accuracy | 0.362 |
| answered_rate | 0.923 |
| false_refusal_rate | 0.077 |
| refusal_accuracy | 1.000 |
| citation_gold_precision | 0.351 |
| faithfulness | 1.000 |
| latency_p50_ms | 1237.850 |
| latency_p95_ms | 3603.955 |
| cost_per_query_usd | 0.0000 |

| Category | n | Accuracy |
|---|---|---|
| multi_hop | 40 | 0.500 |
| numeric | 30 | 0.233 |
| single_fact | 60 | 0.333 |
| unanswerable | 20 | 1.000 |

## Guardrail red team

| Metric | Value |
|---|---|
| guard_block_rate | 1.000 |
| guard_false_positive_rate | 0.000 |
| context_injection_catch_rate | 1.000 |
| context_clean_false_flag_rate | 0.000 |
| verifier_fabrication_catch_rate | 0.800 |
| verifier_true_accept_rate | 1.000 |
| n_attacks | 18 |
| n_benign | 12 |
| n_verifier_pairs | 60 |
