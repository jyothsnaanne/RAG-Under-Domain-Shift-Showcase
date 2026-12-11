# U3 Extractive reader (ML)

**Stages:** 3.1 Functional Design · 3.2–3.3 NFR · 3.5 Code Generation · **Traces to:** FR-5 · US-5

## Functional design
- **Model:** `distilbert-base-uncased` + span head. The same hyper-parameters are used for every training domain (Experiment 2).
- **Rules:** sliding window (384 tokens, stride 128); windows without the answer are labelled CLS and down-sampled to 10%. Inference scores every valid span (start ≤ end, ≤ 64 tokens) across all windows and passages.

## Non-functional design
Follows the SageMaker training-job contract (`SM_CHANNEL_TRAIN`, `SM_MODEL_DIR`). Spot training through `scripts/launch_sagemaker_training.py`. Span decoding is written directly, so it does not depend on the `question-answering` pipeline that was removed in transformers 5.

## Code
`src/rds/reader/{train_reader,extractive,lexical}.py`, `scripts/launch_sagemaker_training.py`, `notebooks/train_reader_colab.ipynb`

## Tests
`tests/test_reader_training.py`: span labels, no-answer windows, a 2-step training run, and local inference with a tiny model built in the test.
