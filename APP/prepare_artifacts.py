from pathlib import Path
import pickle
import re

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
TRAIN_PATH = BASE_DIR / "data" / "train.csv"
ARTIFACT_DIR = BASE_DIR / "artifacts"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

OPTION_COLS = ["A", "B", "C", "D", "E"]

CONTRACTIONS = {
    "don't": "do not", "won't": "will not", "can't": "cannot",
    "isn't": "is not", "aren't": "are not", "wasn't": "was not",
    "weren't": "were not", "hasn't": "has not", "haven't": "have not",
    "hadn't": "had not", "doesn't": "does not", "didn't": "did not",
    "couldn't": "could not", "shouldn't": "should not", "wouldn't": "would not",
    "i'm": "i am", "i've": "i have", "i'll": "i will", "i'd": "i would",
    "you're": "you are", "you've": "you have", "you'll": "you will",
    "he's": "he is", "she's": "she is", "it's": "it is", "that's": "that is",
    "there's": "there is", "they're": "they are", "they've": "they have",
    "they'll": "they will", "we're": "we are", "we've": "we have",
    "we'll": "we will", "what's": "what is", "who's": "who is",
    "let's": "let us", "'s": ""
}

def normalize_whitespace(text):
    return re.sub(r"\s+", " ", text).strip()

def expand_contractions(text):
    for contraction, expansion in CONTRACTIONS.items():
        text = text.replace(contraction, expansion)
    return text

def remove_filler_prefix(text):
    patterns = [
        r"^Pick the best possible answer[:\s]*",
        r"^Determine the correct option[:\s]*",
        r"^Select the most accurate option[:\s]*",
        r"^Identify the correct statement[:\s]*",
        r"^Which of the following is correct[:\s]*",
        r"^Choose the correct answer[\.:\\s]*$",
        r"^List options[:\s]*",
        r"^options[:\s]*",
    ]
    for pattern in patterns:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE).strip()
    return text

def preprocess(text):
    text = remove_filler_prefix(str(text))
    text = expand_contractions(text)
    text = normalize_whitespace(text)
    return text.lower()

def main():
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(f"Missing {TRAIN_PATH}")

    train = pd.read_csv(TRAIN_PATH)
    required = {"prompt", "answer", *OPTION_COLS}
    missing = required.difference(train.columns)
    if missing:
        raise ValueError(f"train.csv is missing columns: {sorted(missing)}")

    prompts = [preprocess(x) for x in train["prompt"]]
    opts = {
        col: [preprocess(x) for x in train[col]]
        for col in OPTION_COLS
    }

    kb = []
    for i in range(len(train)):
        answer = str(train.iloc[i]["answer"])
        if answer not in OPTION_COLS:
            raise ValueError(f"Invalid answer label at row {i}: {answer!r}")
        kb.append(prompts[i] + " " + opts[answer][i])

    print(f"Knowledge base size: {len(kb)}")
    model = SentenceTransformer("all-mpnet-base-v2")

    embeddings = model.encode(
        kb,
        normalize_embeddings=True,
        show_progress_bar=True,
        batch_size=16,
    ).astype(np.float32)

    # Normalized vectors + inner product == cosine similarity ranking.
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, str(ARTIFACT_DIR / "faiss.index"))
    with open(ARTIFACT_DIR / "kb.pkl", "wb") as f:
        pickle.dump(kb, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"Saved FAISS index: {index.ntotal} entries")
    print(f"Saved KB: {len(kb)} documents")

if __name__ == "__main__":
    main()
