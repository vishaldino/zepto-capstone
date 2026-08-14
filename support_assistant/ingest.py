"""
ingest.py
---------
Loads the 8 corpus documents from docs/, chunks them (one chunk per
document — each is already a single short policy paragraph, so no further
splitting is needed), embeds each chunk locally with sentence-transformers
(all-MiniLM-L6-v2, no API key/account needed), and stores the embeddings in
a persistent ChromaDB collection.

Run once before starting the API:
    python ingest.py
"""
import glob
import os
import chromadb
from sentence_transformers import SentenceTransformer

DOCS_DIR = "docs"
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "zepto_policies"
MODEL_NAME = "all-MiniLM-L6-v2"


def load_chunks():
    chunks = []
    for path in sorted(glob.glob(os.path.join(DOCS_DIR, "doc_*.txt"))):
        doc_id = os.path.splitext(os.path.basename(path))[0]  # e.g. "doc_01"
        with open(path, encoding="utf-8") as f:
            text = f.read().strip()
        chunks.append({"id": doc_id, "text": text})
    return chunks


def main():
    chunks = load_chunks()
    print(f"Loaded {len(chunks)} document chunks from {DOCS_DIR}/")

    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode([c["text"] for c in chunks]).tolist()

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION_NAME)

    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=embeddings,
    )
    print(f"Stored {len(chunks)} embedded chunks in ChromaDB collection '{COLLECTION_NAME}' at {CHROMA_DIR}/")


if __name__ == "__main__":
    main()
