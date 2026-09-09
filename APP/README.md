SMART MCQ Solver

Streamlit deployment for the SMART MCQ Solver RAG pipeline.

Pipeline

Question
→ all-mpnet-base-v2
→ FAISS top-20 retrieval
→ BAAI/bge-reranker-base
→ top-5 context
→ facebook/bart-large-mnli
→ Top-3 answer ranking

Local setup

Put your course dataset at data/train.csv, then:

pip install -r requirements.txt
python prepare_artifacts.py
streamlit run app.py

prepare_artifacts.py creates:

artifacts/faiss.index

artifacts/kb.pkl

Commit those artifact files to the deployment repository.