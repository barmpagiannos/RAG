# Τοπική Βάση Semantic RAG (Python, ChromaDB & Gemini API)

Υβριδικό σύστημα **Retrieval-Augmented Generation (RAG)** σε Python που επιτρέπει αναζήτηση και τεκμηριωμένη συνομιλία με τοπικά αρχεία PDF. Η ανάγνωση των εγγράφων, η διανυσματική βάση δεδομένων (`ChromaDB`), το `BM25` και το γραφικό περιβάλλον (`Streamlit`) εκτελούνται τοπικά στον υπολογιστή, ενώ τα embeddings και η σύνθεση των απαντήσεων αξιοποιούν το Gemini API (`google-genai`).

## Περιεχόμενα

| # | Ενότητα | Ετικέτα / Εκφώνηση | Κώδικας |
| --- | --- | --- | --- |
| 01 | **1:** Δοκιμή Σύνδεσης με Gemini API & `.env` | [01_test_gemini.md](01_test_gemini.md) | [01_test_gemini.py](01_test_gemini.py) |
| 02 | **2:** Ανάγνωση PDF, Δομικό Chunking, Πίνακες Markdown & Περιγραφή Εικόνων | [02_chunk_pdf.md](02_chunk_pdf.md) | [02_chunk_pdf.py](02_chunk_pdf.py) |
| 03 | **3:** Batch Embeddings (`gemini-embedding-001`) & Αποθήκευση στη ChromaDB | [03_build_db.md](03_build_db.md) | [03_build_db.py](03_build_db.py) |
| 04 | **4:** Σημασιολογική Ανάκτηση (Cosine Similarity & `RETRIEVAL_QUERY`) | [04_retrieve.md](04_retrieve.md) | [04_retrieve.py](04_retrieve.py) |
| 05 | **5:** Διαδραστικό RAG Chat (CLI, Grounding, Μνήμη & Model Fallback) | [05_rag_chat.md](05_rag_chat.md) | [05_rag_chat.py](05_rag_chat.py) |
| 06 | **6:** Τοπικό Web UI με Streamlit (`localhost:8501`) | [06_rag_app.md](06_rag_app.md) | [06_rag_app.py](06_rag_app.py) |
| Core | **Backend:** `rag_engine` (Incremental Sync, Hybrid Search BM25+RRF, Query Decomposition, Exhaustive Scan & Reranking) | [rag_engine.md](rag_engine.md) | [rag_engine.py](rag_engine.py) |

## Επιπλέον αρχεία

- [requirements.txt](requirements.txt) — Εξαρτήσεις Python (`google-genai`, `python-dotenv`, `pypdf`, `pymupdf4llm`, `chromadb`, `streamlit`).
- [.gitignore](.gitignore) — Αποκλείει `.env`, εικονικά περιβάλλοντα (`.venv/`, `venv/`, `env/`), caches, `chroma_db/` και ενδιάμεσα αρχεία, διατηρώντας τα αρχεία `.docx`.
- [RAG.docx](RAG.docx) — Συνοδευτικό έγγραφο θεωρίας.
- [docs.html](docs.html) — Αυτόνομη, offline σελίδα τεκμηρίωσης HTML.
- `documents/` — Ενεργός φάκελος με τα αρχεία PDF προς ευρετηρίαση.

## Εγκατάσταση και εκκίνηση

1. Δημιουργία και ενεργοποίηση εικονικού περιβάλλοντος (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Εγκατάσταση εξαρτήσεων:

```powershell
pip install -r requirements.txt
```

3. Δημιουργία αρχείου `.env` στη ρίζα του φακέλου:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

4. Εκκίνηση της Web εφαρμογής:

```powershell
streamlit run 06_rag_app.py
```

Η εφαρμογή ανοίγει τοπικά στο `http://localhost:8501`. *(Εναλλακτικά: `python -m streamlit run 06_rag_app.py`.)*

5. Εκτέλεση των μεμονωμένων σταδίων από το τερματικό:

```powershell
python 01_test_gemini.py
python 02_chunk_pdf.py
python 02_chunk_pdf.py --describe-images
python 03_build_db.py
python 04_retrieve.py
python 05_rag_chat.py
```

## Αντιμετώπιση συνηθισμένων προβλημάτων

| Πρόβλημα | Αιτία και λύση |
| --- | --- |
| `503 UNAVAILABLE` ή `429 RESOURCE_EXHAUSTED` | Προσωρινός φόρτος ή όριο ρυθμού API. Το `rag_engine.py` και το `05_rag_chat.py` εφαρμόζουν αυτόματο retry και fallback (`gemini-4-hydrogen` -> `gemini-3.5-flash-lite` -> `gemini-3.1-flash-lite`). |
| Δεν βρίσκονται σχετικά αποσπάσματα | Η ερώτηση είναι εκτός περιεχομένου των PDFs ή το κατώφλι ομοιότητας (`threshold`) είναι υψηλό. Μείωσέ το (π.χ. σε `0.35`-`0.40`). |
| `streamlit` δεν αναγνωρίζεται | Ενεργοποίησε το `.venv` ή τρέξε `python -m streamlit run 06_rag_app.py`. |
| `PermissionError` σε `.docx` | Το αρχείο είναι ανοιχτό στο Microsoft Word. Κλείσε το πριν την ενημέρωσή του. |
