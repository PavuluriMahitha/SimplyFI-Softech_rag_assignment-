# College FAQ RAG Chatbot

Answers questions only from `data/college_faq.csv`.

## How it works
Question -> all-MiniLM-L6-v2 embedding -> FAISS search -> top-k records -> Groq LLM -> grounded answer -> Streamlit UI

## Dataset
Synthetic FAQ data for a fictional college (Northbridge College of Engineering).
65 raw rows, including 3 duplicates and 2 incomplete rows; 60 remain after cleaning.

## Setup
1. Install Python 3.11 or 3.12.
2. Create and activate a virtual environment:
   - Windows: `python -m venv .venv` then `.venv\Scripts\activate`
   - macOS/Linux: `python3 -m venv .venv` then `source .venv/bin/activate`
3. `pip install -r requirements.txt`
4. Copy `.env.example` to `.env` and add your Groq API key.

## Run
- Chatbot: `streamlit run app.py`
- Test report: `python evaluate.py`

The first run downloads the embedding model, so it needs internet.

## Files
| File | Purpose |
|---|---|
| `rag.py` | Data cleaning, embeddings, index, retrieval, generation |
| `app.py` | Streamlit chat interface |
| `evaluate.py` | Test questions and report |
