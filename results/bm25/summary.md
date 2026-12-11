# Results

commit `6192fc4` · retriever `bm25` · model `us.amazon.nova-lite-v1:0`

| Run | n | exact_match | token_f1 | bertscore_f1 | recall@5 | abstain_rate | avg_pred_words | total_cost_usd | retrieval miss / answer error |
|---|---|---|---|---|---|---|---|---|---|
| `exp1__lexical__train-none__test-squad__bm25` | 500 | 0.0 | 14.81 | 9.92 | 92.4 | 0 | 30.2 | — | 38 / 435 |
| `exp1__extractive__train-squad__test-squad__bm25` | 500 | 65.2 | 71.48 | 75.2 | 92.4 | 0 | 3.2 | — | 30 / 106 |
| `exp1__rag__train-squad__test-squad__bm25` | 500 | 76.2 | 85.48 | 86.01 | 92.4 | 1.8 | 3.2 | 0.0425 | 27 / 35 |
| `exp1__agent__train-squad__test-squad__bm25` | 500 | 67.0 | 75.55 | 77.34 | 93.0 | 8.8 | 3.4 | 0.3351 | 29 / 85 |
| `exp1__lexical__train-none__test-covidqa__bm25` | 539 | 0.93 | 31.21 | 19.17 | 86.83 | 0 | 30.8 | — | 71 / 327 |
| `exp1__extractive__train-squad__test-covidqa__bm25` | 539 | 28.2 | 49.59 | 44.01 | 86.83 | 0 | 5.2 | — | 69 / 200 |
| `exp1__rag__train-squad__test-covidqa__bm25` | 539 | 33.02 | 59.22 | 53.43 | 86.83 | 1.67 | 7.4 | 0.0675 | 67 / 152 |
| `exp1__agent__train-squad__test-covidqa__bm25` | 539 | 28.76 | 52.65 | 46.84 | 87.2 | 8.53 | 7.3 | 0.4556 | 68 / 174 |
| `exp2__extractive__train-squad__test-covidqa__bm25` | 539 | 28.2 | 49.59 | 44.01 | 86.83 | 0 | 5.2 | — | 69 / 200 |
| `exp2__extractive__train-covidqa__test-covidqa__bm25` | 539 | 21.15 | 42.28 | 35.91 | 86.83 | 0 | 11.0 | — | 70 / 252 |
| `exp2__extractive__train-squad+covidqa__test-covidqa__bm25` | 539 | 32.47 | 57.15 | 52.41 | 86.83 | 0 | 10.8 | — | 69 / 156 |
| `exp2__rag__train-squad__test-covidqa__bm25` | 539 | 32.1 | 58.84 | 52.84 | 86.83 | 1.67 | 7.5 | 0.0675 | 67 / 155 |
| `exp2__rag__train-covidqa__test-covidqa__bm25` | 539 | 32.47 | 61.55 | 56.07 | 86.83 | 1.11 | 9.8 | 0.0748 | 68 / 132 |
