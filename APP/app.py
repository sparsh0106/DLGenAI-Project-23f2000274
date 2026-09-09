import pickle
from pathlib import Path

import faiss
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer, CrossEncoder
from transformers import pipeline

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"
OPTION_COLS = ["A", "B", "C", "D", "E"]

st.set_page_config(
    page_title="SMART MCQ Solver",
    page_icon="🧠",
    layout="centered",
)

@st.cache_resource(show_spinner="Loading models and retrieval index...")
def load_resources():
    index_path = ARTIFACT_DIR / "faiss.index"
    kb_path = ARTIFACT_DIR / "kb.pkl"

    if not index_path.exists() or not kb_path.exists():
        raise FileNotFoundError(
            "Missing retrieval artifacts. Run prepare_artifacts.py locally "
            "and upload artifacts/faiss.index and artifacts/kb.pkl."
        )

    index = faiss.read_index(str(index_path))
    with kb_path.open("rb") as f:
        kb = pickle.load(f)

    embedding_model = SentenceTransformer("all-mpnet-base-v2")
    reranker = CrossEncoder("BAAI/bge-reranker-base")
    zero_shot = pipeline(
        "zero-shot-classification",
        model="facebook/bart-large-mnli",
    )
    return index, kb, embedding_model, reranker, zero_shot


def solve_mcq(prompt, options):
    index, kb, embedding_model, reranker, zero_shot = load_resources()

    prompt_clean = str(prompt).strip().lower()
    option_values = {
        label: str(options[label]).strip().lower()
        for label in OPTION_COLS
    }

    if not prompt_clean:
        raise ValueError("Please enter a question.")

    missing = [label for label, value in option_values.items() if not value]
    if missing:
        raise ValueError(
            f"Please provide all five options. Missing: {', '.join(missing)}"
        )

    q_emb = embedding_model.encode(
        [prompt_clean],
        normalize_embeddings=True,
    ).astype(np.float32)

    _, indices = index.search(q_emb, k=min(20, index.ntotal))
    docs = [kb[int(i)] for i in indices[0] if int(i) >= 0]

    ce_pairs = [[prompt_clean, doc] for doc in docs]
    ce_scores = reranker.predict(ce_pairs)

    ranked_docs = [
        doc
        for _, doc in sorted(
            zip(ce_scores, docs),
            key=lambda x: float(x[0]),
            reverse=True,
        )
    ]

    context = " ".join(ranked_docs[:5])
    rag_str = f"""
You are solving a multiple-choice examination.
Answer ONLY using the information provided in the context.

Context: {context}

Question: {prompt_clean}

Options
"""

    result = zero_shot(
        rag_str,
        candidate_labels=[option_values[label] for label in OPTION_COLS],
    )

    label_score = dict(zip(result["labels"], result["scores"]))

    ranked = sorted(
        OPTION_COLS,
        key=lambda label: label_score[option_values[label]],
        reverse=True,
    )

    scores = {
        label: float(label_score[option_values[label]])
        for label in OPTION_COLS
    }
    return ranked, scores, ranked_docs[:5]


st.title("🧠 SMART MCQ Solver")
st.caption(
    "RAG-based multiple-choice solver: MPNet + FAISS + "
    "BGE reranking + BART-MNLI."
)

with st.form("mcq_form"):
    prompt = st.text_area(
        "Question",
        placeholder="Enter the MCQ question here...",
        height=140,
    )

    left, right = st.columns(2)
    options = {}
    options["A"] = left.text_area("Option A", height=90)
    options["B"] = right.text_area("Option B", height=90)
    options["C"] = left.text_area("Option C", height=90)
    options["D"] = right.text_area("Option D", height=90)
    options["E"] = st.text_area("Option E", height=90)

    submitted = st.form_submit_button(
        "Solve MCQ",
        type="primary",
        use_container_width=True,
    )

if submitted:
    try:
        with st.spinner("Retrieving, reranking, and solving..."):
            ranked, scores, context_docs = solve_mcq(prompt, options)

        st.success(f"Top prediction: **{ranked[0]}**")

        st.subheader("Top-3 Prediction")
        for rank, label in enumerate(ranked[:3], start=1):
            st.write(f"**{rank}. {label}** — {options[label]}")

        with st.expander("Model scores"):
            rows = [
                {"Option": label, "Score": scores[label]}
                for label in OPTION_COLS
            ]
            st.dataframe(rows, hide_index=True, use_container_width=True)

        with st.expander("Retrieved context"):
            for i, doc in enumerate(context_docs, start=1):
                st.markdown(f"**Document {i}**")
                st.write(doc)

    except Exception as exc:
        st.error(str(exc))

with st.expander("About this system"):
    st.write(
        "The application retrieves the top-20 knowledge-base entries with "
        "all-mpnet-base-v2, reranks them with BAAI/bge-reranker-base, uses "
        "the top-5 entries as context, and ranks the five choices with "
        "facebook/bart-large-mnli."
    )