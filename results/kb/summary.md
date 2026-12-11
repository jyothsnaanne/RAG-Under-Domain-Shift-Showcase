# Results

commit `6192fc4` · retriever `bedrock_kb` · model `us.amazon.nova-lite-v1:0`

| Run | n | exact_match | token_f1 | bertscore_f1 | recall@5 | abstain_rate | avg_pred_words | total_cost_usd | retrieval miss / answer error |
|---|---|---|---|---|---|---|---|---|---|
| `exp1__lexical__train-none__test-squad__bedrock_kb` | 500 | 0.0 | 14.48 | 9.89 | 87.2 | 0 | 30.5 | — | 64 / 407 |
| `exp1__extractive__train-squad__test-squad__bedrock_kb` | 500 | 61.0 | 68.47 | 73.47 | 87.2 | 0 | 3.2 | — | 59 / 88 |
| `exp1__rag__train-squad__test-squad__bedrock_kb` | 500 | 72.4 | 80.38 | 82.02 | 87.2 | 2.6 | 3.4 | 0.043 | 55 / 35 |
| `exp1__agent__train-squad__test-squad__bedrock_kb` | 500 | 63.2 | 72.97 | 74.94 | 89.4 | 9.6 | 3.4 | 0.3423 | 47 / 75 |
| `exp1__lexical__train-none__test-covidqa__bedrock_kb` | 539 | 0.93 | 27.02 | 14.02 | 68.83 | 0 | 30.6 | — | 166 / 251 |
| `exp1__extractive__train-squad__test-covidqa__bedrock_kb` | 539 | 20.59 | 39.71 | 34.85 | 68.83 | 0 | 5.2 | — | 160 / 166 |
| `exp1__rag__train-squad__test-covidqa__bedrock_kb` | 539 | 24.68 | 47.73 | 42.17 | 68.83 | 6.49 | 6.8 | 0.067 | 157 / 123 |
| `exp1__agent__train-squad__test-covidqa__bedrock_kb` | 539 | 21.15 | 43.91 | 37.62 | 70.5 | 16.14 | 7.0 | 0.5428 | 154 / 142 |
| `exp2__extractive__train-squad__test-covidqa__bedrock_kb` | 539 | 20.59 | 39.71 | 34.85 | 68.83 | 0 | 5.2 | — | 160 / 166 |
| `exp2__extractive__train-covidqa__test-covidqa__bedrock_kb` | 539 | 14.47 | 33.84 | 26.78 | 68.83 | 0 | 11.7 | — | 166 / 202 |
| `exp2__extractive__train-squad+covidqa__test-covidqa__bedrock_kb` | 539 | 24.49 | 46.45 | 40.6 | 68.83 | 0 | 12.4 | — | 161 / 127 |
| `exp2__rag__train-squad__test-covidqa__bedrock_kb` | 539 | 24.68 | 48.11 | 42.53 | 68.83 | 6.68 | 7.0 | 0.067 | 157 / 120 |
| `exp2__rag__train-covidqa__test-covidqa__bedrock_kb` | 539 | 24.68 | 49.65 | 44.4 | 68.83 | 5.01 | 9.6 | 0.0743 | 158 / 107 |
