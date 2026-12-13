# ⚖️ LexBanglaRAG — Interactive Demo

Bengali statutory QA demo (49 Acts · 1,575 sections · 180 gold questions), DIU Software Engineering (Data Science).

## Run
Windows: double-click `run_demo.bat`. Or: `pip install -r requirements.txt` then `streamlit run app.py` → http://localhost:8501

## What the demo actually does (say this in the defence)
| | Thesis pipeline (Colab/Kaggle T4) | This live demo (laptop) |
|---|---|---|
| Retriever | BGE-M3 dense + SCE (MRR 0.8087) | BM25 on character 4-grams + SCE (measured live in the *পদ্ধতি ও ডেমো* tab) |
| Answer | Qwen2.5-14B (4-bit NF4) | verbatim relevant clauses of the retrieved statute |
| Abstention | thesis grounding rules | out-of-scope keywords + low-confidence cutoff |

Gold answers are shown only for comparison and are never used for retrieval.

## Optional: make the demo use your real outputs
Put files in `Data/`; the app detects them automatically.
* `model_outputs.csv` — columns `qa_id, rag_answer, closed_book_answer` (export from notebooks 06a / 07). Benchmark questions then show the real Qwen outputs side by side.
* `sce_embeddings.npy` — BGE-M3 embeddings (float32, `normalize_embeddings=True`) of the SCE-enriched sections, in corpus order (acts, then sections as in the JSON). Needs `pip install sentence-transformers` (downloads BAAI/bge-m3 once). A "BGE-M3 dense" option then appears in the sidebar.

## Editing numbers
All thesis results shown in the *গবেষণা ফলাফল* tab live in the `THESIS` dict at the top of `app.py`. Verify them against the final thesis PDF.
