"""RAG pipeline: load, clean, embed, index, retrieve, generate."""
import os
from pathlib import Path

import faiss
import pandas as pd
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

load_dotenv()

DATA_PATH = Path(__file__).parent / "data" / "college_faq.csv"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
NOT_FOUND = "I could not find this information in the provided dataset."

SYSTEM_PROMPT = f"""You are a college FAQ assistant.
Answer using only the retrieved context.
If the context does not contain the answer, say: "{NOT_FOUND}"
Do not invent facts. Do not use outside knowledge.
Keep the answer short."""


def load_data(path=DATA_PATH):
    """Read the CSV and remove missing and duplicate records."""
    df = pd.read_csv(path)
    df = df.dropna(subset=["question", "answer"])
    for col in ["category", "question", "answer"]:
        df[col] = df[col].astype(str).str.strip()
    df = df[(df["question"] != "") & (df["answer"] != "")]
    df = df.drop_duplicates(subset=["question", "answer"])
    return df.reset_index(drop=True)


def make_documents(df):
    """Turn each row into one searchable text chunk."""
    return [
        f"Category: {r.category}\nQuestion: {r.question}\nAnswer: {r.answer}"
        for r in df.itertuples()
    ]


class RAGChatbot:
    def __init__(self):
        self.df = load_data()
        self.documents = make_documents(self.df)
        self.embedder = SentenceTransformer(EMBED_MODEL)
        vectors = self.embedder.encode(self.documents, normalize_embeddings=True)
        # Inner product on normalised vectors equals cosine similarity.
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def retrieve(self, question, top_k=4):
        query = self.embedder.encode([question], normalize_embeddings=True)
        scores, positions = self.index.search(query, top_k)
        return [
            {
                "id": int(self.df.iloc[i]["id"]),
                "score": float(score),
                "text": self.documents[i],
            }
            for score, i in zip(scores[0], positions[0])
            if i != -1
        ]

    def generate(self, question, sources):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is missing. Add it to the .env file.")
        context = "\n\n".join(s["text"] for s in sources)
        response = Groq(api_key=api_key).chat.completions.create(
            model=LLM_MODEL,
            temperature=0,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
            ],
        )
        return response.choices[0].message.content.strip()

    def ask(self, question, top_k=4):
        sources = self.retrieve(question, top_k)
        return self.generate(question, sources), sources
