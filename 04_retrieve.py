import argparse
import os
import random
import time
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "rag_documents"
EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_TOP_K = 4


def embed_query_with_retry(
    client: genai.Client,
    query: str,
    max_retries: int = 5,
    base_delay: float = 2.0,
) -> list[float]:
    """
    Μετατρέπει την ερώτηση του χρήστη σε διάνυσμα χρησιμοποιώντας task_type='RETRIEVAL_QUERY'
    (ασύμμετρη αναζήτηση, σε αντιστοιχία με το 'RETRIEVAL_DOCUMENT' της βάσης).
    """
    for attempt in range(max_retries + 1):
        try:
            response = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=query,
                config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
            )
            return response.embeddings[0].values
        except errors.APIError as e:
            if e.code in (429, 500, 503, 504) and attempt < max_retries:
                wait = base_delay * (2**attempt) + random.uniform(0.2, 1.0)
                print(f"  Προσωρινό σφάλμα API ({e.code}). Επανάληψη σε {wait:.1f}s...")
                time.sleep(wait)
            else:
                raise


def search_collection(
    genai_client: genai.Client,
    collection: chromadb.Collection,
    query: str,
    top_k: int,
) -> None:
    """Εκτελεί σημασιολογική αναζήτηση και εμφανίζει αναλυτικά τα πιο σχετικά chunks."""
    query_vec = embed_query_with_retry(genai_client, query)

    results = collection.query(
        query_embeddings=[query_vec],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    ids = results["ids"][0]
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]

    print(f"\nΒρέθηκαν τα {len(ids)} πιο σχετικά αποσπάσματα για: «{query}»")
    print("=" * 70)

    for rank, (chunk_id, doc, meta, dist) in enumerate(
        zip(ids, docs, metas, dists), start=1
    ):
        # Στον χώρο cosine της ChromaDB: distance = 1 - cosine_similarity
        similarity = 1.0 - float(dist)
        print(
            f"\n[#{rank}] ID: {chunk_id} | "
            f"Ομοιότητα: {similarity:.4f} ({similarity * 100:.1f}%) | "
            f"Απόσταση: {dist:.4f}"
        )
        print(
            f"     Πηγή: {meta.get('source', '?')} | "
            f"Σελίδα: {meta.get('page', '?')} | "
            f"Ενότητα: {meta.get('section', '?')} | "
            f"Τύπος: {meta.get('content_type', 'text')}"
        )
        print("-" * 70)
        print(doc)
        print("-" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Στάδιο 4: Σημασιολογική αναζήτηση (Retrieval) πάνω στη ChromaDB"
    )
    parser.add_argument(
        "query",
        nargs="?",
        default=None,
        help="Προαιρετική ερώτηση για άμεση αναζήτηση (αλλιώς ανοίγει διαδραστική γραμμή).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Πλήθος αποσπασμάτων προς ανάκτηση (προεπιλογή: {DEFAULT_TOP_K}).",
    )
    args = parser.parse_args()

    if not CHROMA_DIR.exists():
        print(f"Σφάλμα: Δεν βρέθηκε ο φάκελος '{CHROMA_DIR}'. Τρέξε πρώτα το 03_build_db.py!")
        return

    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("Σφάλμα: Δεν βρέθηκε το GEMINI_API_KEY στο .env!")
        return

    genai_client = genai.Client(api_key=api_key)
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    try:
        collection = chroma_client.get_collection(name=COLLECTION_NAME)
    except Exception:
        print(f"Σφάλμα: Η συλλογή '{COLLECTION_NAME}' δεν υπάρχει. Τρέξε το 03_build_db.py!")
        return

    total = collection.count()
    if total == 0:
        print("Η βάση ChromaDB είναι άδεια. Τρέξε το 03_build_db.py!")
        return

    if args.query:
        search_collection(genai_client, collection, args.query, args.top_k)
        return

    print("=" * 70)
    print(f"ΣΤΑΔΙΟ 4 — ΣΗΜΑΣΙΟΛΟΓΙΚΗ ΑΝΑΖΗΤΗΣΗ (CHROMA DB: {total} chunks)")
    print("=" * 70)
    print("Γράψε μια ερώτηση στα Ελληνικά ή στα Αγγλικά για να δεις ποια αποσπάσματα")
    print("βρίσκει η βάση (πριν καν σταλούν στο LLM). Γράψε 'exit' για έξοδο.")

    while True:
        try:
            query = input("\nΕρώτηση αναζήτησης> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nΈξοδος.")
            break

        if not query:
            continue
        if query.lower() in {"exit", "quit", "q", "έξοδος"}:
            print("Έξοδος.")
            break

        search_collection(genai_client, collection, query, args.top_k)


if __name__ == "__main__":
    main()
