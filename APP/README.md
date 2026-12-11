# SMART MCQ Solver — Streamlit RAG Application

Interactive **Streamlit** web application deploying the Milestone 3 Retrieval-Augmented Generation (RAG) multiple-choice solver from the `My_Choice` branch.

## Inference Pipeline

```text
Question + Options (A–E)
  → SentenceTransformer (all-mpnet-base-v2)
  → FAISS Top-20 Semantic Retrieval
  → Cross-Encoder Reranking (BAAI/bge-reranker-base → Top-5 Context)
  → Zero-Shot Scoring (facebook/bart-large-mnli)
  → Top-3 Ranked Answer Predictions
```

## Local Setup

1. Ensure `data/train.csv` is present inside `APP/data/`.
2. Install dependencies, build the FAISS index, and launch Streamlit:

```bash
pip install -r requirements.txt
python prepare_artifacts.py
streamlit run app.py
```

## Files

- `app.py` — Streamlit UI and live RAG inference pipeline.
- `prepare_artifacts.py` — Offline script that encodes the knowledge base and generates `artifacts/faiss.index` and `artifacts/kb.pkl`.
- `requirements.txt` — Python dependencies (`streamlit`, `faiss-cpu`, `sentence-transformers`, `transformers`, `torch`, etc.).
