import json
import os
import random
import time
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

CHUNKS_FILE = Path("chunks.json")
CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "rag_documents"
EMBEDDING_MODEL = "gemini-embedding-001"
BATCH_SIZE = 20


def sanitize_metadata(meta: dict) -> dict:
    """Η ChromaDB δέχεται μόνο str, int, float ή bool στα metadata."""
    clean = {}
    for k, v in meta.items():
        if isinstance(v, (str, int, float, bool)):
            clean[k] = v
        elif v is not None:
            clean[k] = str(v)
    return clean


def embed_batch_with_retry(
    client: genai.Client,
    texts: list[str],
    max_retries: int = 5,
    base_delay: float = 2.0,
) -> list[list[float]]:
    """
    Μετατρέπει ένα πακέτο (batch) κειμένων σε διανύσματα μέσω Gemini API,
    με εκθετική οπισθοχώρηση (exponential backoff + jitter) σε προσωρινά σφάλματα 503/429.
    """
    for attempt in range(max_retries + 1):
        try:
            response = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=texts,
                config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
            )
            return [emb.values for emb in response.embeddings]
        except errors.APIError as e:
            if e.code in (429, 500, 503, 504) and attempt < max_retries:
                wait = base_delay * (2**attempt) + random.uniform(0.2, 1.0)
                print(f"    Προσωρινό σφάλμα API ({e.code}). Επανάληψη σε {wait:.1f}s...")
                time.sleep(wait)
            else:
                raise


def main():
    # 1. Έλεγχος ύπαρξης chunks.json από το Στάδιο 2
    if not CHUNKS_FILE.exists():
        print(f"Σφάλμα: Δεν βρέθηκε το '{CHUNKS_FILE}'. Τρέξε πρώτα το 02_chunk_pdf.py!")
        return

    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    if not chunks:
        print("Το chunks.json είναι άδειο.")
        return

    # 2. Σύνδεση με Gemini API
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("Σφάλμα: Δεν βρέθηκε το GEMINI_API_KEY στο .env!")
        return

    genai_client = genai.Client(api_key=api_key)

    # 3. Σύνδεση με τοπική βάση ChromaDB (αποθηκεύεται μόνιμα στον φάκελο chroma_db/)
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    # 4. Έλεγχος προόδου (Checkpointing): παραλείπουμε chunks που υπάρχουν ήδη στη βάση
    existing_ids = set(collection.get(include=[])["ids"])
    pending = [c for c in chunks if c["id"] not in existing_ids]

    print(f"Σύνολο chunks στο {CHUNKS_FILE}: {len(chunks)}")
    print(f"Ήδη αποθηκευμένα στη ChromaDB:  {len(existing_ids)}")
    print(f"Προς επεξεργασία (embeddings):  {len(pending)}")

    if pending:
        total_batches = (len(pending) + BATCH_SIZE - 1) // BATCH_SIZE
        print(f"\nΔημιουργία embeddings με '{EMBEDDING_MODEL}' σε {total_batches} πακέτα...")

        for batch_idx in range(0, len(pending), BATCH_SIZE):
            batch = pending[batch_idx : batch_idx + BATCH_SIZE]
            batch_num = (batch_idx // BATCH_SIZE) + 1

            ids = [c["id"] for c in batch]
            texts = [c["text"] for c in batch]
            metas = [sanitize_metadata(c["metadata"]) for c in batch]

            print(f"  Πακέτο [{batch_num}/{total_batches}] ({len(batch)} chunks)...")
            vectors = embed_batch_with_retry(genai_client, texts)

            # Αποθηκεύουμε αμέσως κάθε πακέτο στη βάση (checkpoint)
            collection.upsert(
                ids=ids,
                documents=texts,
                embeddings=vectors,
                metadatas=metas,
            )
            time.sleep(0.5)
    else:
        print("\nΌλα τα chunks υπάρχουν ήδη στη βάση! Δεν χρειάστηκαν νέες κλήσεις API.")

    # 5. Εκπαιδευτική σύνοψη & έλεγχος αποθηκευμένου διανύσματος
    total_stored = collection.count()
    sample = collection.peek(limit=1)

    print("\n" + "=" * 60)
    print("ΣΥΝΟΨΗ ΣΤΑΔΙΟΥ 3 (VECTOR DATABASE - CHROMADB)")
    print("=" * 60)
    print(f"Φάκελος βάσης:           {CHROMA_DIR}/")
    print(f"Όνομα συλλογής:          {COLLECTION_NAME}")
    print(f"Συνολικά chunks στη βάση:{total_stored}")
    print(f"Μοντέλο Embeddings:      {EMBEDDING_MODEL}")

    if sample["embeddings"] is not None and len(sample["embeddings"]) > 0:
        vec = sample["embeddings"][0]
        preview_nums = [round(float(x), 5) for x in vec[:6]]
        print(f"Διάσταση διανύσματος:    {len(vec)} αριθμοί ανά chunk")
        print(f"Δείγμα ({sample['ids'][0]}):   {preview_nums} ...")
        print(f"Metadata δείγματος:      {sample['metadatas'][0]}")


if __name__ == "__main__":
    main()
