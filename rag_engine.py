import json
import math
import os
import random
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Callable, Optional

import chromadb
import pymupdf4llm
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

# =============================================================================
# ΡΥΘΜΙΣΕΙΣ (CONFIG)
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = BASE_DIR / "documents"
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "rag_documents"
SUPPORTED_EXTENSIONS = (".pdf",)

EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_CHAT_MODEL = "gemini-4-hydrogen"
FAST_UTILITY_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODELS = [
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
]

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
BATCH_SIZE = 20
DEFAULT_TOP_K = 4
DEFAULT_MIN_SIMILARITY = 0.45
MAX_HISTORY_TURNS = 4
RRF_K = 60
MAX_EXHAUSTIVE_CHUNKS = 15

SYSTEM_INSTRUCTION = """Είσαι ένας βοηθός μελέτης και έρευνας που απαντά αποκλειστικά με βάση τα παρεχόμενα αποσπάσματα εγγράφων (RAG).

Κανόνες:
1. Απάντησε πάντα στη γλώσσα που ρωτάει ο χρήστης (π.χ. στα Ελληνικά αν η ερώτηση είναι στα Ελληνικά, ακόμα κι αν τα αποσπάσματα είναι στα Αγγλικά).
2. Χρησιμοποίησε ΜΟΝΟ πληροφορίες που υπάρχουν στα παρεχόμενα αποσπάσματα. Μην επινοείς στοιχεία.
3. Αν τα αποσπάσματα δεν περιέχουν αρκετές πληροφορίες για να απαντήσεις, πες το ξεκάθαρα στον χρήστη.
4. Να αναφέρεις τις πηγές σου με σαφήνεια (π.χ. Αρχείο, Σελίδα X, Ενότητα Y).
5. Αν τα αποσπάσματα περιέχουν πίνακες ή αριθμητικά αποτελέσματα, απόδωσέ τα με ακρίβεια."""


# =============================================================================
# ΣΥΝΔΕΣΗ ΜΕ GEMINI API & CHROMADB
# =============================================================================
def get_genai_client() -> genai.Client:
    """Φορτώνει το .env και επιστρέφει αρχικοποιημένο Gemini client."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Δεν βρέθηκε το GEMINI_API_KEY στο αρχείο .env!")
    return genai.Client(api_key=api_key)


def get_collection() -> chromadb.Collection:
    """Συνδέεται στην τοπική μόνιμη βάση ChromaDB και επιστρέφει τη συλλογή."""
    CHROMA_DIR.mkdir(exist_ok=True)
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def get_indexed_sources(collection: Optional[chromadb.Collection] = None) -> dict[str, int]:
    """Επιστρέφει λεξικό {όνομα_αρχείου: πλήθος_chunks} για όσα αρχεία υπάρχουν ήδη στη βάση."""
    col = collection or get_collection()
    if col.count() == 0:
        return {}
    data = col.get(include=["metadatas"])
    counts = Counter(
        m.get("source", "Άγνωστο") for m in (data.get("metadatas") or []) if m
    )
    return dict(sorted(counts.items()))


# =============================================================================
# ΔΙΑΧΕΙΡΙΣΗ ΑΡΧΕΙΩΝ (ΑΠΟΚΛΕΙΣΤΙΚΑ ΜΕΣΑ ΣΤΟΝ ΦΑΚΕΛΟ documents/)
# =============================================================================
def _resolve_in_documents(path_or_name: str | Path) -> Path:
    """Επιβεβαιώνει ότι η διαδρομή βρίσκεται ΑΠΟΚΛΕΙΣΤΙΚΑ μέσα στον φάκελο documents/."""
    DOCUMENTS_DIR.mkdir(exist_ok=True)
    docs_root = DOCUMENTS_DIR.resolve()
    candidate = Path(path_or_name)
    resolved = candidate.resolve() if candidate.is_absolute() else (docs_root / candidate.name).resolve()
    try:
        resolved.relative_to(docs_root)
    except ValueError as exc:
        raise ValueError(
            f"Μη επιτρεπτή διαδρομή εκτός του φακέλου '{DOCUMENTS_DIR.name}/': {path_or_name}"
        ) from exc
    if resolved == docs_root:
        raise ValueError("Μη έγκυρο όνομα αρχείου.")
    return resolved


def list_documents() -> list[Path]:
    """Επιστρέφει τα υποστηριζόμενα αρχεία που βρίσκονται μέσα στον φάκελο documents/."""
    DOCUMENTS_DIR.mkdir(exist_ok=True)
    return sorted(
        p for p in DOCUMENTS_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def save_document(filename: str, data: bytes) -> Path:
    """Αποθηκεύει ένα νέο αρχείο αποκλειστικά μέσα στον φάκελο documents/."""
    safe_name = Path(filename).name
    if Path(safe_name).suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Μη υποστηριζόμενος τύπος αρχείου '{safe_name}'. "
            f"Επιτρέπονται: {', '.join(SUPPORTED_EXTENSIONS)}"
        )
    dest = _resolve_in_documents(safe_name)
    dest.write_bytes(data)
    return dest


def delete_document(
    filename: str,
    collection: Optional[chromadb.Collection] = None,
) -> dict:
    """
    Διαγράφει ένα αρχείο ΑΠΟΚΛΕΙΣΤΙΚΑ από τον φάκελο documents/
    και αφαιρεί αμέσως τα chunks του από τη ChromaDB.
    """
    safe_name = Path(filename).name
    target = _resolve_in_documents(safe_name)
    file_deleted = False
    if target.exists() and target.is_file():
        target.unlink()
        file_deleted = True

    col = collection or get_collection()
    chunks_removed = 0
    if col.count() > 0:
        existing = col.get(where={"source": safe_name}, include=[])
        chunk_ids = existing.get("ids") or []
        if chunk_ids:
            col.delete(ids=chunk_ids)
            chunks_removed = len(chunk_ids)

    return {
        "name": safe_name,
        "file_deleted": file_deleted,
        "chunks_removed": chunks_removed,
    }


def call_with_retry(
    func: Callable,
    max_retries: int = 4,
    base_delay: float = 1.5,
):
    """Εκτελεί κλήση API με εκθετική οπισθοχώρηση (exponential backoff + jitter) σε 429/503."""
    for attempt in range(max_retries + 1):
        try:
            return func()
        except errors.APIError as e:
            if e.code in (429, 500, 503, 504) and attempt < max_retries:
                wait = base_delay * (2**attempt) + random.uniform(0.2, 1.0)
                time.sleep(wait)
            else:
                raise


# =============================================================================
# ΣΤΑΔΙΟ 2: ΕΞΥΠΝΗ ΑΝΑΓΝΩΣΗ & ΔΟΜΙΚΟΣ ΤΕΜΑΧΙΣΜΟΣ PDF
# =============================================================================
def _clean_markdown(text: str) -> str:
    text = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", text)
    text = re.sub(r"<!--\s*(Start|End) of picture text\s*-->", "", text)
    text = text.replace("<br>", " ")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_into_semantic_blocks(md_text: str) -> list[dict]:
    lines = md_text.splitlines()
    blocks: list[dict] = []
    i = 0

    while i < len(lines):
        stripped = lines[i].strip()
        if not stripped:
            i += 1
            continue

        if stripped.startswith("|"):
            table_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i].strip())
                i += 1
            blocks.append({"type": "table", "text": "\n".join(table_lines)})
            continue

        if re.match(r"^#{1,6}\s+", stripped):
            clean_heading = re.sub(r"^#{1,6}\s+", "", stripped).replace("**", "").strip()
            blocks.append({"type": "heading", "text": stripped, "title": clean_heading})
            i += 1
            continue

        para_lines = []
        while i < len(lines):
            cur = lines[i].strip()
            if not cur or cur.startswith("|") or re.match(r"^#{1,6}\s+", cur):
                break
            para_lines.append(cur)
            i += 1
        blocks.append({"type": "paragraph", "text": " ".join(para_lines)})

    return blocks


def _split_large_table(table_text: str, max_chars: int) -> list[str]:
    if len(table_text) <= max_chars:
        return [table_text]

    lines = table_text.splitlines()
    if len(lines) <= 3:
        return [table_text]

    header = lines[:2]
    rows = lines[2:]
    parts = []
    current_rows = list(header)

    for row in rows:
        candidate = "\n".join(current_rows + [row])
        if len(candidate) > max_chars and len(current_rows) > 2:
            parts.append("\n".join(current_rows))
            current_rows = list(header) + [row]
        else:
            current_rows.append(row)

    if len(current_rows) > 2:
        parts.append("\n".join(current_rows))
    return parts


def _build_chunks_from_blocks(
    blocks: list[dict],
    source_name: str,
    page_num: int,
    initial_section: str,
) -> tuple[list[dict], str]:
    chunks: list[dict] = []
    current_section = initial_section
    buffer: list[str] = []
    buffer_has_table = False

    def flush_buffer():
        nonlocal buffer, buffer_has_table
        if not buffer:
            return
        text = "\n\n".join(buffer).strip()
        if text:
            chunks.append(
                {
                    "text": text,
                    "metadata": {
                        "source": source_name,
                        "page": page_num,
                        "section": current_section,
                        "content_type": "table" if buffer_has_table else "text",
                        "has_table": buffer_has_table,
                    },
                }
            )
        if not buffer_has_table and len(text) > CHUNK_OVERLAP:
            tail = text[-CHUNK_OVERLAP:]
            first_space = tail.find(" ")
            overlap_text = tail[first_space + 1 :].strip() if first_space != -1 else ""
            buffer = [f"...{overlap_text}"] if overlap_text else []
        else:
            buffer = []
        buffer_has_table = False

    for block in blocks:
        btype = block["type"]
        btext = block["text"]

        if btype == "heading":
            if sum(len(x) for x in buffer) > CHUNK_SIZE // 2:
                flush_buffer()
                buffer = []
            current_section = block["title"]
            buffer.append(btext)
            continue

        if btype == "table":
            for part in _split_large_table(btext, CHUNK_SIZE + 300):
                if buffer and sum(len(x) for x in buffer) + len(part) > CHUNK_SIZE:
                    flush_buffer()
                    buffer = []
                buffer.append(part)
                buffer_has_table = True
                if len(part) > CHUNK_SIZE // 2:
                    flush_buffer()
                    buffer = []
            continue

        if buffer and sum(len(x) for x in buffer) + len(btext) > CHUNK_SIZE:
            flush_buffer()
        buffer.append(btext)

    if buffer:
        joined = "\n\n".join(buffer).strip()
        if joined and not (len(buffer) == 1 and joined.startswith("...")):
            chunks.append(
                {
                    "text": joined,
                    "metadata": {
                        "source": source_name,
                        "page": page_num,
                        "section": current_section,
                        "content_type": "table" if buffer_has_table else "text",
                        "has_table": buffer_has_table,
                    },
                }
            )

    return chunks, current_section


def chunk_pdf_file(pdf_path: Path) -> list[dict]:
    """
    Διαβάζει ένα αρχείο PDF σε καθαρό Markdown (κρατώντας ακέραιους τους πίνακες)
    και επιστρέφει λίστα chunks με μοναδικά IDs ανά αρχείο.
    """
    pages = pymupdf4llm.to_markdown(
        str(pdf_path),
        page_chunks=True,
        header=False,
        footer=False,
    )

    chunks: list[dict] = []
    current_section = "Εισαγωγή"

    for page_data in pages:
        page_num = int(page_data["metadata"]["page_number"])
        cleaned_md = _clean_markdown(page_data["text"])
        blocks = _split_into_semantic_blocks(cleaned_md)
        page_chunks, current_section = _build_chunks_from_blocks(
            blocks=blocks,
            source_name=pdf_path.name,
            page_num=page_num,
            initial_section=current_section,
        )
        chunks.extend(page_chunks)

    for idx, ch in enumerate(chunks, start=1):
        ch["id"] = f"{pdf_path.name}::c{idx:04d}"

    return chunks


# =============================================================================
# ΣΤΑΔΙΟ 3: ΔΥΝΑΜΙΚΟΣ ΣΥΓΧΡΟΝΙΣΜΟΣ ΒΑΣΗΣ (INCREMENTAL SYNC)
# =============================================================================
def _sanitize_metadata(meta: dict) -> dict:
    clean = {}
    for k, v in meta.items():
        if isinstance(v, (str, int, float, bool)):
            clean[k] = v
        elif v is not None:
            clean[k] = str(v)
    return clean


def _embed_documents_batch(client: genai.Client, texts: list[str]) -> list[list[float]]:
    response = call_with_retry(
        lambda: client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=texts,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
        )
    )
    return [emb.values for emb in response.embeddings]


def sync_database(
    selected_pdf_paths: Optional[list[Path]] = None,
    force_rebuild: bool = False,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> dict:
    """
    Συγχρονίζει τη ChromaDB ώστε να περιέχει ΑΚΡΙΒΩΣ τα επιλεγμένα αρχεία από το documents/:
    - Επιτρέπει ΜΟΝΟ αρχεία μέσα στον φάκελο documents/ (δεν αγγίζει άλλους φακέλους όπως το stuff/).
    - Διαγράφει chunks από αρχεία που αφαιρέθηκαν (χωρίς να αγγίζει τα υπόλοιπα).
    - Κάνει chunking & embeddings μόνο για τα νέα αρχεία (ή για όλα αν force_rebuild=True).
    """
    def report(msg: str, frac: float) -> None:
        if progress_callback:
            progress_callback(msg, max(0.0, min(1.0, frac)))

    collection = get_collection()
    candidate_paths = list_documents() if selected_pdf_paths is None else selected_pdf_paths
    selected_map: dict[str, Path] = {}
    for p in candidate_paths:
        resolved = _resolve_in_documents(p)
        if resolved.is_file() and resolved.suffix.lower() in SUPPORTED_EXTENSIONS:
            selected_map[resolved.name] = resolved
    indexed = get_indexed_sources(collection)

    removed: list[str] = []
    added: list[str] = []
    kept: list[str] = []

    if force_rebuild:
        report("Καθαρισμός υπάρχουσας βάσης για πλήρη επαναδημιουργία...", 0.05)
        for src_name in list(indexed.keys()):
            collection.delete(where={"source": src_name})
            removed.append(src_name)
        indexed = {}

    # 1. Αφαίρεση PDFs που δεν είναι πλέον επιλεγμένα
    to_remove = sorted(set(indexed.keys()) - set(selected_map.keys()))
    for src_name in to_remove:
        report(f"Αφαίρεση από τη βάση: {src_name}", 0.1)
        collection.delete(where={"source": src_name})
        removed.append(src_name)

    # 2. Προσθήκη νέων PDFs
    to_add_names = sorted(set(selected_map.keys()) - set(indexed.keys()))
    kept = sorted(set(selected_map.keys()) & set(indexed.keys()))

    if to_add_names:
        genai_client = get_genai_client()
        total_files = len(to_add_names)

        for file_idx, name in enumerate(to_add_names):
            pdf_path = selected_map[name]
            base_frac = 0.15 + (0.80 * file_idx / total_files)
            report(f"Ανάγνωση & τεμαχισμός: {name}...", base_frac)

            chunks = chunk_pdf_file(pdf_path)
            if not chunks:
                continue

            total_batches = (len(chunks) + BATCH_SIZE - 1) // BATCH_SIZE
            for b_start in range(0, len(chunks), BATCH_SIZE):
                batch = chunks[b_start : b_start + BATCH_SIZE]
                b_num = (b_start // BATCH_SIZE) + 1
                sub_frac = base_frac + (0.80 / total_files) * (b_num / max(1, total_batches))
                report(
                    f"Embeddings για {name} (πακέτο {b_num}/{total_batches})...",
                    sub_frac,
                )

                ids = [c["id"] for c in batch]
                texts = [c["text"] for c in batch]
                metas = [_sanitize_metadata(c["metadata"]) for c in batch]
                vectors = _embed_documents_batch(genai_client, texts)

                collection.upsert(
                    ids=ids,
                    documents=texts,
                    embeddings=vectors,
                    metadatas=metas,
                )
                time.sleep(0.3)

            added.append(name)

    report("Ο συγχρονισμός της βάσης ολοκληρώθηκε!", 1.0)
    return {
        "added": added,
        "removed": removed,
        "kept": kept,
        "total_chunks": collection.count(),
        "sources": get_indexed_sources(collection),
    }


# =============================================================================
# ΣΤΑΔΙΟ 4 & 5: HYBRID RETRIEVAL (DENSE + BM25 + RRF), QUERY DECOMPOSITION,
#              EXHAUSTIVE SCAN, RERANKING & ΠΑΡΑΓΩΓΗ ΑΠΑΝΤΗΣΗΣ (RAG)
# =============================================================================
def _normalize_text(text: str) -> str:
    """Κανονικοποίηση κειμένου (πεζά, αφαίρεση τόνων/διακριτικών, τελικό ς -> σ)."""
    decomposed = unicodedata.normalize("NFD", text.lower())
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return stripped.replace("ς", "σ")


def _tokenize(text: str) -> list[str]:
    """Χωρίζει κείμενο σε κανονικοποιημένα tokens (Ελληνικά & Αγγλικά)."""
    norm = _normalize_text(text)
    return [tok for tok in re.findall(r"[a-zα-ω0-9]+", norm) if len(tok) >= 2]


def _get_corpus_items(
    collection: chromadb.Collection,
    source_filter: Optional[list[str]] = None,
) -> list[dict]:
    """Φορτώνει όλα τα chunks της συλλογής (με προαιρετικό φίλτρο αρχείων)."""
    if collection.count() == 0:
        return []
    get_kwargs: dict = {"include": ["documents", "metadatas"]}
    if source_filter:
        get_kwargs["where"] = {"source": {"$in": source_filter}}
    data = collection.get(**get_kwargs)
    ids = data.get("ids") or []
    docs = data.get("documents") or []
    metas = data.get("metadatas") or []
    return [
        {"id": cid, "text": doc or "", "metadata": meta or {}}
        for cid, doc, meta in zip(ids, docs, metas)
    ]


def _bm25_search(
    query: str,
    corpus_items: list[dict],
    top_n: int,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[dict]:
    """
    Τοπική αναζήτηση BM25 (Okapi) πάνω σε όλα τα chunks, με υποστήριξη
    Ελληνικών χωρίς τόνους και ελαφριάς αντιστοίχισης ρίζας (prefix) για κλίσεις.
    """
    q_tokens = _tokenize(query)
    if not q_tokens or not corpus_items:
        return []

    doc_tokens_list: list[list[str]] = []
    doc_freqs: list[Counter] = []
    df: Counter = Counter()

    for item in corpus_items:
        meta = item["metadata"]
        searchable = f"{meta.get('section', '')} {item['text']}"
        toks = _tokenize(searchable)
        doc_tokens_list.append(toks)
        tf = Counter(toks)
        doc_freqs.append(tf)
        for tok in tf:
            df[tok] += 1

    n_docs = len(corpus_items)
    avg_dl = sum(len(t) for t in doc_tokens_list) / max(1, n_docs)

    scored: list[tuple[float, dict]] = []
    for idx, item in enumerate(corpus_items):
        tf_map = doc_freqs[idx]
        dl = len(doc_tokens_list[idx])
        if dl == 0:
            continue

        score = 0.0
        for qt in q_tokens:
            exact_tf = tf_map.get(qt, 0)
            eff_tf = float(exact_tf)
            eff_df = df.get(qt, 0)

            # Ελαφριά αντιστοίχιση ρίζας για ελληνικές/αγγλικές κλίσεις (π.χ. παθητικό/παθητικά)
            if exact_tf == 0 and len(qt) >= 5 and qt.isalpha():
                stem = qt[: min(len(qt) - 1, 6)]
                stem_tf = sum(cnt for tok, cnt in tf_map.items() if tok.startswith(stem))
                if stem_tf > 0:
                    eff_tf = 0.7 * stem_tf
                    eff_df = max(
                        1,
                        sum(1 for t_map in doc_freqs if any(t.startswith(stem) for t in t_map)),
                    )

            if eff_tf <= 0:
                continue
            idf = math.log(1.0 + (n_docs - eff_df + 0.5) / (eff_df + 0.5))
            denom = eff_tf + k1 * (1.0 - b + b * (dl / max(1.0, avg_dl)))
            score += idf * (eff_tf * (k1 + 1.0)) / denom

        if score > 0.0:
            scored.append((score, item))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    results = []
    for bm25_score, item in scored[:top_n]:
        results.append(
            {
                "id": item["id"],
                "text": item["text"],
                "metadata": item["metadata"],
                "bm25_score": bm25_score,
            }
        )
    return results


def scan_corpus_for_terms(
    collection: chromadb.Collection,
    terms: list[str],
    source_filter: Optional[list[str]] = None,
    max_matches: int = MAX_EXHAUSTIVE_CHUNKS,
) -> dict:
    """
    Πλήρης σάρωση ΟΛΩΝ των chunks της βάσης για ακριβείς/κλιτές εμφανίσεις όρων.
    Εξαλείφει το όριο του top_k σε ερωτήσεις τύπου «λέει πουθενά σε όλα τα έγγραφα για X;».
    """
    corpus_items = _get_corpus_items(collection, source_filter=source_filter)
    norm_terms = []
    for t in terms:
        nt = _normalize_text(t).strip()
        if len(nt) >= 2 and nt not in norm_terms:
            norm_terms.append(nt)

    if not norm_terms or not corpus_items:
        return {
            "total_scanned": len(corpus_items),
            "total_matches": 0,
            "terms": terms,
            "matches": [],
            "matching_sources": {},
        }

    matched: list[tuple[int, dict]] = []
    for item in corpus_items:
        meta = item["metadata"]
        haystack = _normalize_text(f"{meta.get('section', '')}\n{item['text']}")
        hits = 0
        for nt in norm_terms:
            count = haystack.count(nt)
            if count == 0 and " " not in nt and len(nt) >= 6 and nt.isalpha():
                stem = nt[: max(5, len(nt) - 2)]
                count = haystack.count(stem)
            hits += count
        if hits > 0:
            matched.append((hits, item))

    matched.sort(key=lambda pair: pair[0], reverse=True)
    source_counts = Counter(item["metadata"].get("source", "?") for _, item in matched)

    chunks_out = []
    for hits, item in matched[:max_matches]:
        chunks_out.append(
            {
                "id": item["id"],
                "text": item["text"],
                "metadata": item["metadata"],
                "similarity": 0.0,
                "lexical_hits": hits,
                "match_source": "exhaustive_scan",
            }
        )

    return {
        "total_scanned": len(corpus_items),
        "total_matches": len(matched),
        "terms": terms,
        "matches": chunks_out,
        "matching_sources": dict(sorted(source_counts.items())),
    }


def _call_json_utility(
    genai_client: genai.Client,
    prompt: str,
    primary_model: str = FAST_UTILITY_MODEL,
) -> Optional[dict]:
    """Εκτελεί γρήγορη βοηθητική κλήση JSON (για query analysis / reranking) με fallback."""
    candidates = [primary_model] + [m for m in FALLBACK_MODELS if m != primary_model]
    for idx, model_name in enumerate(candidates):
        try:
            response = call_with_retry(
                lambda m=model_name: genai_client.models.generate_content(
                    model=m,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.0,
                        response_mime_type="application/json",
                    ),
                ),
                max_retries=1,
                base_delay=1.0,
            )
            raw = (response.text or "").strip()
            if raw.startswith("```"):
                raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
            return json.loads(raw)
        except errors.APIError as e:
            if e.code in (404, 429, 500, 503, 504) and idx + 1 < len(candidates):
                continue
            return None
        except Exception:
            return None
    return None


def analyze_query(
    genai_client: genai.Client,
    query: str,
    history: Optional[list[tuple[str, str]]] = None,
) -> dict:
    """
    Αναλύει την ερώτηση του χρήστη:
    1. Επιλύει follow-up αναφορές με βάση το ιστορικό.
    2. Διασπά σύνθετες/πολλαπλές ερωτήσεις σε ανεξάρτητα sub_queries (Query Decomposition).
    3. Εντοπίζει ερωτήσεις καθολικού ελέγχου (is_exhaustive) όπως «λέει πουθενά σε όλα τα έγγραφα...»
       και εξάγει τους όρους σάρωσης (search_terms) σε Ελληνικά & Αγγλικά.
    """
    fallback_query = query
    if history and len(query.split()) <= 5:
        fallback_query = f"{history[-1][0]} {query}"
    fallback = {
        "sub_queries": [fallback_query],
        "is_exhaustive": False,
        "search_terms": [],
    }

    hist_block = ""
    if history:
        recent = history[-2:]
        hist_lines = [f"Χρήστης: {q}\nΒοηθός: {a[:250]}" for q, a in recent]
        hist_block = "Πρόσφατο ιστορικό:\n" + "\n---\n".join(hist_lines) + "\n\n"

    prompt = (
        "Ανάλυσε την ερώτηση του χρήστη για ένα σύστημα ανάκτησης εγγράφων (RAG) και επέστρεψε ΜΟΝΟ JSON.\n\n"
        f"{hist_block}"
        f"Τρέχουσα ερώτηση χρήστη: {query}\n\n"
        "Κανόνες:\n"
        "1. sub_queries: Λίστα από 1 έως 4 αυτοτελείς ερωτήσεις αναζήτησης. "
        "Αν η ερώτηση περιέχει 2+ ξεχωριστά θέματα/ερωτήματα, σπάσε τα σε ξεχωριστά sub_queries. "
        "Αν είναι follow-up (π.χ. 'και τι είναι...;', 'εξήγησε το δεύτερο'), κάνε την αυτοτελή χρησιμοποιώντας το ιστορικό.\n"
        "2. is_exhaustive: true ΜΟΝΟ αν ο χρήστης ρωτάει αν κάτι αναφέρεται ΠΟΥΘΕΝΑ / ΣΕ ΟΛΑ ΤΑ ΕΓΓΡΑΦΑ / "
        "σε ποια σημεία εμφανίζεται / αν υπάρχει αναφορά ή ορισμός κάπου στη βάση. Αλλιώς false.\n"
        "3. search_terms: Αν is_exhaustive=true, δώσε 1 έως 5 σύντομους όρους αναζήτησης "
        "(τόσο στα Ελληνικά όσο και στα Αγγλικά αν έχει νόημα, π.χ. [\"τρανζίστορ\", \"transistor\"]). "
        "Αλλιώς κενή λίστα [].\n\n"
        'Επέστρεψε JSON με ακριβώς τα κλειδιά: {"sub_queries": [...], "is_exhaustive": false, "search_terms": [...]}'
    )

    parsed = _call_json_utility(genai_client, prompt)
    if not isinstance(parsed, dict):
        return fallback

    raw_subs = parsed.get("sub_queries")
    sub_queries = [
        str(s).strip() for s in (raw_subs if isinstance(raw_subs, list) else []) if str(s).strip()
    ][:4]
    if not sub_queries:
        sub_queries = [fallback_query]

    is_exhaustive = bool(parsed.get("is_exhaustive", False))
    raw_terms = parsed.get("search_terms")
    search_terms = [
        str(t).strip() for t in (raw_terms if isinstance(raw_terms, list) else []) if str(t).strip()
    ][:6]

    return {
        "sub_queries": sub_queries,
        "is_exhaustive": is_exhaustive,
        "search_terms": search_terms,
    }


def rerank_chunks(
    genai_client: genai.Client,
    query: str,
    sub_queries: list[str],
    candidates: list[dict],
    top_n: int,
) -> list[dict]:
    """
    Βαθμολογεί (0-10) τα υποψήφια αποσπάσματα με γρήγορο LLM reranker
    ώστε να κρατηθούν τα πιο σχετικά για όλα τα υπο-ερωτήματα.
    """
    if len(candidates) <= 1:
        return candidates[:top_n]

    items_text = []
    for idx, ch in enumerate(candidates):
        meta = ch.get("metadata", {})
        preview = ch.get("text", "")[:650].replace("\n", " ")
        items_text.append(
            f"[{idx}] ({meta.get('source', '?')}, Σελ. {meta.get('page', '?')}, "
            f"Ενότητα: {meta.get('section', '?')}): {preview}"
        )

    sub_str = " | ".join(sub_queries)
    prompt = (
        "Βαθμολόγησε πόσο σχετικό είναι κάθε απόσπασμα για να απαντηθεί η ερώτηση του χρήστη "
        "(κλίμακα 0 έως 10, όπου 0 = εντελώς άσχετο, 10 = απαντά απευθείας).\n"
        "Αν η ερώτηση έχει πολλαπλά υπο-ερωτήματα, δώσε υψηλή βαθμολογία σε αποσπάσματα που απαντούν "
        "έστω και σε ΕΝΑ από αυτά.\n\n"
        f"Ερώτηση χρήστη: {query}\n"
        f"Υπο-ερωτήματα: {sub_str}\n\n"
        "Υποψήφια αποσπάσματα:\n" + "\n".join(items_text) + "\n\n"
        'Επέστρεψε ΜΟΝΟ JSON: {"scores": [{"index": 0, "score": 8}, ...]}'
    )

    parsed = _call_json_utility(genai_client, prompt)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("scores"), list):
        return candidates[:top_n]

    score_map: dict[int, float] = {}
    for entry in parsed["scores"]:
        if isinstance(entry, dict) and "index" in entry and "score" in entry:
            try:
                i = int(entry["index"])
                s = float(entry["score"])
                if 0 <= i < len(candidates):
                    score_map[i] = max(0.0, min(10.0, s))
            except (TypeError, ValueError):
                continue

    if not score_map:
        return candidates[:top_n]

    ranked = []
    for idx, ch in enumerate(candidates):
        ch_copy = dict(ch)
        ch_copy["rerank_score"] = score_map.get(idx, 0.0)
        ranked.append(ch_copy)

    ranked.sort(
        key=lambda c: (c.get("rerank_score", 0.0), c.get("rrf_score", 0.0), c.get("similarity", 0.0)),
        reverse=True,
    )

    filtered = [c for c in ranked if c.get("rerank_score", 0.0) >= 3.0]
    if filtered:
        return filtered[:top_n]
    return ranked[:top_n]


def retrieve_chunks(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    source_filter: Optional[list[str]] = None,
    genai_client: Optional[genai.Client] = None,
    collection: Optional[chromadb.Collection] = None,
    use_hybrid: bool = True,
    candidate_k: Optional[int] = None,
    corpus_items: Optional[list[dict]] = None,
) -> list[dict]:
    """
    Ανακτά τα πιο σχετικά chunks χρησιμοποιώντας Hybrid Search (Dense Vector + BM25 + RRF)
    ή καθαρή σημασιολογική αναζήτηση αν use_hybrid=False.
    """
    col = collection or get_collection()
    total_count = col.count()
    if total_count == 0:
        return []

    client = genai_client or get_genai_client()
    emb_resp = call_with_retry(
        lambda: client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=query,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
        )
    )
    query_vec = emb_resp.embeddings[0].values

    n_candidates = min(candidate_k or (max(top_k * 3, 12) if use_hybrid else top_k), total_count)
    query_kwargs = {
        "query_embeddings": [query_vec],
        "n_results": n_candidates,
        "include": ["documents", "metadatas", "distances"],
    }
    if source_filter:
        query_kwargs["where"] = {"source": {"$in": source_filter}}

    results = col.query(**query_kwargs)
    dense_list: list[dict] = []
    if results["ids"] and results["ids"][0]:
        for chunk_id, doc, meta, dist in zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            similarity = 1.0 - float(dist)
            dense_list.append(
                {
                    "id": chunk_id,
                    "text": doc,
                    "metadata": meta,
                    "similarity": similarity,
                }
            )

    if not use_hybrid:
        return [c for c in dense_list if c["similarity"] >= min_similarity][:top_k]

    # Hybrid Search: συνδυασμός Dense + BM25 μέσω Reciprocal Rank Fusion (RRF)
    items = corpus_items if corpus_items is not None else _get_corpus_items(col, source_filter=source_filter)
    bm25_list = _bm25_search(query, items, top_n=n_candidates)

    fused: dict[str, dict] = {}
    for rank, ch in enumerate(dense_list, start=1):
        cid = ch["id"]
        fused[cid] = {
            "id": cid,
            "text": ch["text"],
            "metadata": ch["metadata"],
            "similarity": ch["similarity"],
            "bm25_score": 0.0,
            "rrf_score": 1.0 / (RRF_K + rank),
            "match_source": "dense",
        }

    for rank, ch in enumerate(bm25_list, start=1):
        cid = ch["id"]
        rrf_add = 1.0 / (RRF_K + rank)
        if cid in fused:
            fused[cid]["bm25_score"] = ch["bm25_score"]
            fused[cid]["rrf_score"] += rrf_add
            fused[cid]["match_source"] = "hybrid"
        else:
            fused[cid] = {
                "id": cid,
                "text": ch["text"],
                "metadata": ch["metadata"],
                "similarity": 0.0,
                "bm25_score": ch["bm25_score"],
                "rrf_score": rrf_add,
                "match_source": "bm25",
            }

    # Κρατάμε chunks που είτε πέρασαν το min_similarity στο dense είτε βρέθηκαν από BM25
    valid = [
        ch for ch in fused.values()
        if ch["similarity"] >= min_similarity or ch["bm25_score"] > 0.0
    ]
    valid.sort(key=lambda c: (c["rrf_score"], c["similarity"], c["bm25_score"]), reverse=True)
    return valid[: (candidate_k or top_k)]


def build_augmented_prompt(
    query: str,
    chunks: list[dict],
    history: Optional[list[tuple[str, str]]] = None,
    exhaustive_info: Optional[dict] = None,
) -> str:
    """Συνθέτει το Augmented Prompt (ιστορικό + πλήρης σάρωση αν υπάρχει + αποσπάσματα + ερώτηση)."""
    parts = []

    if history:
        parts.append("=== ΙΣΤΟΡΙΚΟ ΠΡΟΣΦΑΤΗΣ ΣΥΝΟΜΙΛΙΑΣ ===")
        for prev_q, prev_a in history[-MAX_HISTORY_TURNS:]:
            parts.append(f"Χρήστης: {prev_q}\nΒοηθός: {prev_a}")
        parts.append("")

    if exhaustive_info:
        terms_str = ", ".join(exhaustive_info.get("terms", []))
        src_summary = ", ".join(
            f"{src} ({cnt})" for src, cnt in exhaustive_info.get("matching_sources", {}).items()
        )
        parts.append("=== ΑΠΟΤΕΛΕΣΜΑ ΠΛΗΡΟΥΣ ΣΑΡΩΣΗΣ ΟΛΗΣ ΤΗΣ ΒΑΣΗΣ ===")
        parts.append(
            f"Σαρώθηκαν ΟΛΑ τα {exhaustive_info['total_scanned']} αποσπάσματα της βάσης "
            f"για τους όρους [{terms_str}]. "
            f"Συνολικές εμφανίσεις (chunks): {exhaustive_info['total_matches']}."
            + (f" Αρχεία: {src_summary}." if src_summary else " Δεν βρέθηκε καμία εμφάνιση σε κανένα έγγραφο.")
        )
        parts.append("")

    parts.append("=== ΑΠΟΣΠΑΣΜΑΤΑ ΑΠΟ ΤΑ ΕΓΓΡΑΦΑ ===")
    for idx, ch in enumerate(chunks, start=1):
        meta = ch["metadata"]
        score_info = f"Ομοιότητα: {ch['similarity'] * 100:.1f}%"
        if ch.get("bm25_score", 0.0) > 0:
            score_info += f" | BM25: {ch['bm25_score']:.2f}"
        if ch.get("rerank_score") is not None:
            score_info += f" | Rerank: {ch['rerank_score']:.1f}/10"
        header = (
            f"[Απόσπασμα {idx} | ID: {ch['id']} | "
            f"Αρχείο: {meta.get('source', '?')} | "
            f"Σελίδα: {meta.get('page', '?')} | "
            f"Ενότητα: {meta.get('section', '?')} | "
            f"{score_info}]"
        )
        parts.append(f"{header}\n{ch['text']}\n")

    parts.append("=== ΕΡΩΤΗΣΗ ΧΡΗΣΤΗ ===")
    parts.append(query)
    return "\n".join(parts)


def ask_rag(
    query: str,
    history: Optional[list[tuple[str, str]]] = None,
    top_k: int = DEFAULT_TOP_K,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    primary_model: str = DEFAULT_CHAT_MODEL,
    source_filter: Optional[list[str]] = None,
    use_hybrid: bool = True,
    use_query_decomposition: bool = True,
    use_reranking: bool = True,
) -> dict:
    """
    Εκτελεί ολόκληρο τον κύκλο RAG:
    Query Decomposition / Exhaustive Detection -> Hybrid Retrieval (Dense + BM25 + RRF)
    -> Reranking -> Augmentation -> Generation με fallback.
    """
    genai_client = get_genai_client()
    collection = get_collection()

    if collection.count() == 0:
        return {
            "answer": "Η βάση RAG είναι άδεια. Ανέβασε τουλάχιστον ένα PDF και πάτησε «Χτίσιμο / Ενημέρωση Βάσης».",
            "model_used": None,
            "sources": [],
            "retrieval_meta": {},
        }

    # 1. Ανάλυση & διάσπαση ερώτησης (Query Decomposition + Exhaustive Check)
    if use_query_decomposition:
        analysis = analyze_query(genai_client, query, history)
        sub_queries = analysis["sub_queries"]
        is_exhaustive = analysis["is_exhaustive"]
        search_terms = analysis["search_terms"]
    else:
        rq = f"{history[-1][0]} {query}" if (history and len(query.split()) <= 5) else query
        sub_queries = [rq]
        is_exhaustive = False
        search_terms = []

    corpus_items = _get_corpus_items(collection, source_filter=source_filter) if (use_hybrid or is_exhaustive) else None
    per_query_candidates = max(top_k * 3, 12)

    # 2. Hybrid Retrieval για κάθε υπο-ερώτημα και συγχώνευση χωρίς διπλότυπα
    merged: dict[str, dict] = {}
    for sq in sub_queries:
        sq_chunks = retrieve_chunks(
            query=sq,
            top_k=top_k,
            min_similarity=min_similarity,
            source_filter=source_filter,
            genai_client=genai_client,
            collection=collection,
            use_hybrid=use_hybrid,
            candidate_k=per_query_candidates,
            corpus_items=corpus_items,
        )
        for ch in sq_chunks:
            cid = ch["id"]
            if cid not in merged:
                merged[cid] = dict(ch)
            else:
                merged[cid]["similarity"] = max(merged[cid].get("similarity", 0.0), ch.get("similarity", 0.0))
                merged[cid]["bm25_score"] = max(merged[cid].get("bm25_score", 0.0), ch.get("bm25_score", 0.0))
                merged[cid]["rrf_score"] = max(merged[cid].get("rrf_score", 0.0), ch.get("rrf_score", 0.0))

    # 3. Πλήρης σάρωση βάσης αν η ερώτηση είναι καθολικού ελέγχου ("λέει πουθενά...")
    exhaustive_info: Optional[dict] = None
    if is_exhaustive and search_terms:
        exhaustive_info = scan_corpus_for_terms(
            collection=collection,
            terms=search_terms,
            source_filter=source_filter,
            max_matches=MAX_EXHAUSTIVE_CHUNKS,
        )
        for ch in exhaustive_info["matches"]:
            cid = ch["id"]
            if cid not in merged:
                merged[cid] = dict(ch)
            else:
                merged[cid]["lexical_hits"] = ch.get("lexical_hits", 0)

    candidates = sorted(
        merged.values(),
        key=lambda c: (
            c.get("lexical_hits", 0),
            c.get("rrf_score", 0.0),
            c.get("similarity", 0.0),
            c.get("bm25_score", 0.0),
        ),
        reverse=True,
    )

    # Αν έγινε πλήρης σάρωση και βρέθηκαν 0 εμφανίσεις σε όλη τη βάση, απαντάμε με βεβαιότητα
    if exhaustive_info and exhaustive_info["total_matches"] == 0 and not candidates:
        terms_str = ", ".join(exhaustive_info["terms"])
        return {
            "answer": (
                f"Έγινε πλήρης σάρωση και των {exhaustive_info['total_scanned']} αποσπασμάτων της βάσης "
                f"για τους όρους ({terms_str}): δεν βρέθηκε καμία αναφορά σε κανένα έγγραφο."
            ),
            "model_used": None,
            "sources": [],
            "retrieval_meta": {
                "sub_queries": sub_queries,
                "is_exhaustive": True,
                "total_scanned": exhaustive_info["total_scanned"],
                "total_matches": 0,
                "hybrid": use_hybrid,
                "reranked": False,
            },
        }

    if not candidates:
        return {
            "answer": (
                f"Δεν βρέθηκαν αρκετά σχετικά αποσπάσματα στα επιλεγμένα αρχεία "
                f"(κατώφλι ομοιότητας {min_similarity:.2f}). "
                "Δοκίμασε άλλη διατύπωση ή χαμήλωσε το κατώφλι ομοιότητας."
            ),
            "model_used": None,
            "sources": [],
            "retrieval_meta": {
                "sub_queries": sub_queries,
                "is_exhaustive": is_exhaustive,
                "hybrid": use_hybrid,
                "reranked": False,
            },
        }

    # 4. Υπολογισμός τελικού πλήθους & Reranking
    if exhaustive_info and exhaustive_info["total_matches"] > 0:
        effective_top_k = min(max(top_k, len(exhaustive_info["matches"])), MAX_EXHAUSTIVE_CHUNKS)
        chunks = candidates[:effective_top_k]
        did_rerank = False
    else:
        effective_top_k = min(top_k * len(sub_queries), 10) if len(sub_queries) > 1 else top_k
        if use_reranking and len(candidates) > effective_top_k:
            chunks = rerank_chunks(
                genai_client=genai_client,
                query=query,
                sub_queries=sub_queries,
                candidates=candidates[: max(effective_top_k * 3, 15)],
                top_n=effective_top_k,
            )
            did_rerank = True
        else:
            chunks = candidates[:effective_top_k]
            did_rerank = False

    retrieval_meta = {
        "sub_queries": sub_queries,
        "is_exhaustive": is_exhaustive,
        "total_scanned": exhaustive_info["total_scanned"] if exhaustive_info else None,
        "total_matches": exhaustive_info["total_matches"] if exhaustive_info else None,
        "hybrid": use_hybrid,
        "reranked": did_rerank,
    }

    prompt = build_augmented_prompt(query, chunks, history, exhaustive_info=exhaustive_info)
    candidate_models = [primary_model] + [
        m for m in FALLBACK_MODELS if m != primary_model
    ]

    last_error = None
    for idx, model_name in enumerate(candidate_models):
        try:
            response = call_with_retry(
                lambda m=model_name: genai_client.models.generate_content(
                    model=m,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_INSTRUCTION,
                        temperature=0.2,
                    ),
                ),
                max_retries=2,
                base_delay=1.5,
            )
            return {
                "answer": (response.text or "").strip(),
                "model_used": model_name,
                "sources": chunks,
                "retrieval_meta": retrieval_meta,
            }
        except errors.APIError as e:
            last_error = e
            if e.code in (404, 429, 500, 503, 504) and idx + 1 < len(candidate_models):
                continue
            raise

    raise last_error
