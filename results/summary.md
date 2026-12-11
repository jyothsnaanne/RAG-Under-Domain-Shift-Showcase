# Results

commit `unknown` · retriever `bm25` · model `us.amazon.nova-lite-v1:0`

| Run | n | exact_match | token_f1 | bertscore_f1 | recall@5 | abstain_rate | avg_pred_words | total_cost_usd | retrieval miss / answer error |
|---|---|---|---|---|---|---|---|---|---|
| `exp1__lexical__train-none__test-squad__bm25` | 500 | 0.0 | 14.81 | — | 92.4 | 0 | 30.2 | — | 38 / 435 |
| `exp1__lexical__train-none__test-covidqa__bm25` | 539 | 0.93 | 31.21 | — | 87.01 | 0 | 30.8 | — | 70 / 328 |
