# Smart MCQ Prediction — Deep Learning & Generative AI Project (`23f2000274`)

End-to-end NLP, representation learning, fine-tuning, and Retrieval-Augmented Generation (RAG) project built for the **IIT Madras BS in Data Science & Applications — Deep Learning and Generative AI (DLGenAI)** capstone.

Given a multiple-choice question (`prompt`) and five candidate answers (`A`–`E`), the models rank the top-3 most likely answers, evaluated using **Mean Average Precision at 3 (MAP@3)** across **2,000 training** and **500 test** questions.

---

## Branch Architecture (Project Milestones)

Each engineering milestone is maintained on its dedicated branch so every modeling paradigm remains self-contained and reproducible:

| Branch | Milestone / Approach | Key Notebooks & Artifacts | Core Technique |
| :--- | :--- | :--- | :--- |
| **`main`** | Project Overview & Dataset | [`README.md`](README.md), [`data/`](data/README.md) | Shared dataset (`train.csv`, `test.csv`), documentation, and license |
| **[`Scratch`](https://github.com/sparsh0106/DLGenAI-Project-23f2000274/tree/Scratch)** | **Model 1 — From Scratch** | `scratch_main.ipynb`, `submission_m1.csv` | Custom text preprocessing, word + character n-gram TF-IDF vectorization, cosine similarity ranking (**MAP@3: 0.3749**) |
| **[`Pre-trained`](https://github.com/sparsh0106/DLGenAI-Project-23f2000274/tree/Pre-trained)** | **Model 2 — Pre-trained Embeddings** | `pre-trained_main.ipynb`, `submission_m2.csv` | Dense semantic embeddings via `Qwen/Qwen3-VL-Embedding-2B` (`sentence-transformers`) for prompt-to-option similarity ranking |
| **[`My_Choice`](https://github.com/sparsh0106/DLGenAI-Project-23f2000274/tree/My_Choice)** | **Model 3 — LoRA Fine-Tuning, RAG & Streamlit App** | `fine_tuned.ipynb`, `my_choice.ipynb`, `my_choice2.ipynb`, `APP/` | LoRA fine-tuned `bert-base-uncased` (`AutoModelForMultipleChoice`), FAISS + `all-mpnet-base-v2` + `BAAI/bge-reranker-base` RAG pipeline, and interactive Streamlit deployment (`APP/app.py`) |

---

## Repository Structure (`main`)

```text
DLGenAI-Project-23f2000274/
├── data/
│   ├── README.md        # Dataset schema and split summary
│   ├── train.csv        # 2,000 labeled 5-option MCQs
│   └── test.csv         # 500 unlabeled 5-option test MCQs
├── .gitignore           # Excludes wandb logs, caches, checkpoints, and envs
├── LICENSE              # MIT License
└── README.md            # Project documentation and milestone index
```

---

## Getting Started

### 1. Clone and Inspect Any Milestone Branch
```bash
git clone https://github.com/sparsh0106/DLGenAI-Project-23f2000274.git
cd DLGenAI-Project-23f2000274

# Explore Milestone 1 (TF-IDF from Scratch)
git checkout Scratch

# Explore Milestone 2 (Pre-trained Qwen3 Embeddings)
git checkout Pre-trained

# Explore Milestone 3 (LoRA BERT, FAISS RAG & Streamlit App)
git checkout My_Choice
```

### 2. Run the Interactive Streamlit RAG Solver (`My_Choice` branch)
```bash
git checkout My_Choice
cd APP
pip install -r requirements.txt
python prepare_artifacts.py
streamlit run app.py
```

---

## Evaluation Metric

Predictions output the top-3 ranked option letters (e.g., `A B C`) per question, scored by **MAP@3**:

$$\text{AP@3} = \begin{cases} 1.0 & \text{if correct answer is rank 1} \\ 0.5 & \text{if correct answer is rank 2} \\ \frac{1}{3} & \text{if correct answer is rank 3} \\ 0.0 & \text{otherwise} \end{cases}$$

---

## License

This project is licensed under the [MIT License](LICENSE).

## Author

**Sparsh Agarwal** (`23f2000274`) — [GitHub](https://github.com/sparsh0106) · [LinkedIn](https://www.linkedin.com/in/sparsh-agarwal-4b443b304/)
