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
CHAT_MODEL = "gemini-4-hydrogen"
FALLBACK_MODELS = [
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
]

DEFAULT_TOP_K = 4
DEFAULT_MIN_SIMILARITY = 0.45
MAX_HISTORY_TURNS = 4

SYSTEM_INSTRUCTION = """Είσαι ένας βοηθός μελέτης και έρευνας που απαντά αποκλειστικά με βάση τα παρεχόμενα αποσπάσματα εγγράφων (RAG).

Κανόνες:
1. Απάντησε πάντα στη γλώσσα που ρωτάει ο χρήστης (π.χ. στα Ελληνικά αν η ερώτηση είναι στα Ελληνικά, ακόμα κι αν τα αποσπάσματα είναι στα Αγγλικά).
2. Χρησιμοποίησε ΜΟΝΟ πληροφορίες που υπάρχουν στα παρεχόμενα αποσπάσματα. Μην επινοείς στοιχεία.
3. Αν τα αποσπάσματα δεν περιέχουν αρκετές πληροφορίες για να απαντήσεις, πες το ξεκάθαρα στον χρήστη.
4. Να αναφέρεις τις πηγές σου με σαφήνεια (π.χ. Σελίδα X, Ενότητα Y).
5. Αν τα αποσπάσματα περιέχουν πίνακες ή αριθμητικά αποτελέσματα, απόδωσέ τα με ακρίβεια."""


def call_with_retry(func, max_retries: int = 5, base_delay: float = 2.0):
    """Εκτελεί κλήση API με εκθετική οπισθοχώρηση (exponential backoff + jitter) σε 429/503."""
    for attempt in range(max_retries + 1):
        try:
            return func()
        except errors.APIError as e:
            if e.code in (429, 500, 503, 504) and attempt < max_retries:
                wait = base_delay * (2**attempt) + random.uniform(0.2, 1.0)
                print(f"  Προσωρινό σφάλμα API ({e.code}). Επανάληψη σε {wait:.1f}s...")
                time.sleep(wait)
            else:
                raise


def retrieve_chunks(
    genai_client: genai.Client,
    collection: chromadb.Collection,
    query: str,
    top_k: int,
    min_similarity: float,
) -> list[dict]:
    """Ανακτά τα Top-K πιο σχετικά chunks από τη ChromaDB φιλτράροντας με κατώφλι ομοιότητας."""
    emb_resp = call_with_retry(
        lambda: genai_client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=query,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
        )
    )
    query_vec = emb_resp.embeddings[0].values

    results = collection.query(
        query_embeddings=[query_vec],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    matched = []
    for chunk_id, doc, meta, dist in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        similarity = 1.0 - float(dist)
        if similarity >= min_similarity:
            matched.append(
                {
                    "id": chunk_id,
                    "text": doc,
                    "metadata": meta,
                    "similarity": similarity,
                }
            )
    return matched


def build_augmented_prompt(
    query: str,
    chunks: list[dict],
    history: list[tuple[str, str]],
) -> str:
    """Συνθέτει το Augmented Prompt με ιστορικό συνομιλίας, ανακτημένα αποσπάσματα και ερώτηση."""
    parts = []

    if history:
        parts.append("=== ΙΣΤΟΡΙΚΟ ΠΡΟΣΦΑΤΗΣ ΣΥΝΟΜΙΛΙΑΣ ===")
        for prev_q, prev_a in history[-MAX_HISTORY_TURNS:]:
            parts.append(f"Χρήστης: {prev_q}\nΒοηθός: {prev_a}")
        parts.append("")

    parts.append("=== ΑΠΟΣΠΑΣΜΑΤΑ ΑΠΟ ΤΑ ΕΓΓΡΑΦΑ ===")
    for idx, ch in enumerate(chunks, start=1):
        meta = ch["metadata"]
        header = (
            f"[Απόσπασμα {idx} | ID: {ch['id']} | "
            f"Αρχείο: {meta.get('source', '?')} | "
            f"Σελίδα: {meta.get('page', '?')} | "
            f"Ενότητα: {meta.get('section', '?')} | "
            f"Ομοιότητα: {ch['similarity'] * 100:.1f}%]"
        )
        parts.append(f"{header}\n{ch['text']}\n")

    parts.append("=== ΕΡΩΤΗΣΗ ΧΡΗΣΤΗ ===")
    parts.append(query)
    return "\n".join(parts)


def generate_answer(
    genai_client: genai.Client,
    augmented_prompt: str,
    primary_model: str,
) -> tuple[str, str]:
    """
    Στέλνει το Augmented Prompt στο Gemini και επιστρέφει (απάντηση, μοντέλο_που_απάντησε).
    Αν το κύριο μοντέλο έχει 503 (high demand) ή 429, δοκιμάζει αυτόματα εφεδρικά μοντέλα.
    """
    candidate_models = [primary_model] + [
        m for m in FALLBACK_MODELS if m != primary_model
    ]

    last_error = None
    for idx, model_name in enumerate(candidate_models):
        try:
            response = call_with_retry(
                lambda m=model_name: genai_client.models.generate_content(
                    model=m,
                    contents=augmented_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_INSTRUCTION,
                        temperature=0.2,
                    ),
                ),
                max_retries=2,
                base_delay=1.5,
            )
            return (response.text or "").strip(), model_name
        except errors.APIError as e:
            last_error = e
            if e.code in (404, 429, 500, 503, 504) and idx + 1 < len(candidate_models):
                next_model = candidate_models[idx + 1]
                print(
                    f"  Το '{model_name}' δεν είναι διαθέσιμο ({e.code}). "
                    f"Μετάβαση στο εφεδρικό μοντέλο '{next_model}'..."
                )
            else:
                raise

    raise last_error


def main():
    parser = argparse.ArgumentParser(
        description="Στάδιο 5: Πλήρης διαδραστική συνομιλία RAG με τα PDF σου"
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Πλήθος αποσπασμάτων προς ανάκτηση (προεπιλογή: {DEFAULT_TOP_K}).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_MIN_SIMILARITY,
        help=f"Ελάχιστη ομοιότητα Cosine Similarity (προεπιλογή: {DEFAULT_MIN_SIMILARITY}).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=CHAT_MODEL,
        help=f"Κύριο μοντέλο Gemini για απαντήσεις (προεπιλογή: {CHAT_MODEL}).",
    )
    parser.add_argument(
        "--show-context",
        action="store_true",
        help="Εμφανίζει και το πλήρες κείμενο των αποσπασμάτων που στάλθηκαν στο Gemini.",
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

    print("=" * 70)
    print(f"ΣΤΑΔΙΟ 5 — RAG CHAT ΜΕ ΤΑ PDF ΣΟΥ ({total} chunks | Μοντέλο: {args.model})")
    print("=" * 70)
    print("Ρώτησε οτιδήποτε για τα έγγραφά σου στα Ελληνικά ή στα Αγγλικά.")
    print("Εντολές: 'clear' (καθαρισμός ιστορικού), 'exit' (έξοδος).")

    history: list[tuple[str, str]] = []

    while True:
        try:
            query = input("\nΕσύ> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nΑντίο!")
            break

        if not query:
            continue
        if query.lower() in {"exit", "quit", "q", "έξοδος"}:
            print("Αντίο!")
            break
        if query.lower() in {"clear", "καθαρισμός"}:
            history.clear()
            print("Το ιστορικό συνομιλίας καθαρίστηκε.")
            continue

        # Αν υπάρχει ιστορικό και η ερώτηση είναι πολύ σύντομη follow-up,
        # εμπλουτίζουμε ελαφρά το ερώτημα ανάκτησης με την προηγούμενη ερώτηση.
        retrieval_query = query
        if history and len(query.split()) <= 5:
            retrieval_query = f"{history[-1][0]} {query}"

        chunks = retrieve_chunks(
            genai_client=genai_client,
            collection=collection,
            query=retrieval_query,
            top_k=args.top_k,
            min_similarity=args.threshold,
        )

        if not chunks:
            print(
                "\nGemini (RAG)> Δεν βρήκα αρκετά σχετικά αποσπάσματα στα έγγραφά σου "
                f"(κατώφλι ομοιότητας {args.threshold:.2f}). Δοκίμασε να διατυπώσεις "
                "διαφορετικά την ερώτηση ή χαμήλωσε το --threshold."
            )
            continue

        if args.show_context:
            print("\n--- Αποσπάσματα που στέλνονται στο Gemini ---")
            for idx, ch in enumerate(chunks, start=1):
                m = ch["metadata"]
                print(
                    f"[{idx}] {ch['id']} | Σελ. {m.get('page')} | "
                    f"{m.get('section')} | {ch['similarity']*100:.1f}%"
                )
                print(ch["text"][:300] + ("..." if len(ch["text"]) > 300 else ""))
                print("-" * 50)

        prompt = build_augmented_prompt(query, chunks, history)
        answer, used_model = generate_answer(genai_client, prompt, args.model)

        print("\n" + "=" * 70)
        print(f"Gemini (RAG | {used_model})>")
        print(answer)
        print("-" * 70)
        print("Πηγές που χρησιμοποιήθηκαν:")
        for ch in chunks:
            m = ch["metadata"]
            print(
                f"  • {m.get('source', '?')} | Σελ. {m.get('page', '?')} | "
                f"{m.get('section', '?')} ({ch['similarity'] * 100:.1f}%)"
            )
        print("=" * 70)

        history.append((query, answer))


if __name__ == "__main__":
    main()
