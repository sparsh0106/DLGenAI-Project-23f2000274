# Dataset (`data/`)

Multiple-choice question dataset for the **Smart MCQ Prediction** project.

## Files

| File | Rows | Columns | Description |
| :--- | ---: | :--- | :--- |
| `train.csv` | 2,000 | `prompt`, `A`, `B`, `C`, `D`, `E`, `answer` (plus ID) | Labeled training split used for TF-IDF fitting, knowledge-base construction, LoRA fine-tuning, and MAP@3 validation. |
| `test.csv` | 500 | `prompt`, `A`, `B`, `C`, `D`, `E` (plus ID) | Held-out test split used to generate top-3 ranked answer submissions (`submission_m1.csv`, `submission_m2.csv`, `submission_m3_f.csv`). |
