# 06_rag_app.py

Οπτικό περιβάλλον (Frontend) σε `Streamlit` για την τοπική βάση RAG. Τρέχει τοπικά στον browser (`http://localhost:8501`) και καλεί αποκλειστικά το `rag_engine.py` για διαχείριση αρχείων PDF, συγχρονισμό της `ChromaDB` και απαντήσεις RAG με πλήρη προβολή πηγών.

## Σύνοψη

| Χαρακτηριστικό | Τιμή |
| --- | --- |
| Στάδιο | 6 — Τοπικό Web UI |
| Framework | `Streamlit` |
| Backend | `rag_engine.py` |
| Διεύθυνση | `http://localhost:8501` |
| Προεπιλεγμένο μοντέλο | `gemini-3.5-flash-lite` (με fallback) |
| Εξαρτήσεις | `streamlit`, `rag_engine.py` και οι εξαρτήσεις του |

## Εκτέλεση

```powershell
streamlit run 06_rag_app.py
```

Εναλλακτικά:

```powershell
python -m streamlit run 06_rag_app.py
```

## Κατάσταση συνεδρίας (`st.session_state`)

- `messages`: Λίστα μηνυμάτων συνομιλίας (`role`, `content`, `model_used`, `sources`, `retrieval_meta`).
- `uploader_key`: Ακέραιος μετρητής που αυξάνεται μετά από κάθε αποθήκευση PDF, ώστε να καθαρίζεται αυτόματα το `st.file_uploader`.

## Βοηθητικές συναρτήσεις

- `list_local_pdfs()`: Καλεί το `rag_engine.list_documents()` για να επιστρέψει τα `.pdf` του φακέλου `documents/`.
- `render_sources(sources, model_used=None, retrieval_meta=None)`:
  - Εμφανίζει γραμμή caption με το μοντέλο που απάντησε, τυχόν στατιστικά πλήρους σάρωσης (`total_scanned`, `total_matches`) και πλήθος υπο-ερωτημάτων.
  - Δημιουργεί αναπτυσσόμενο expander `Πηγές που χρησιμοποιήθηκαν (N)` με τυχόν διάσπαση ερώτησης (`sub_queries`) και για κάθε chunk: όνομα αρχείου, σελίδα, ενότητα, ομοιότητα %, `BM25`, `Rerank`, `Εμφανίσεις`, τύπο και αυτούσιο κείμενο.

## Δομή διεπαφής

### Πλαϊνή μπάρα (Sidebar)

1. **Μεταφόρτωση PDFs:** `st.file_uploader` (πολλαπλή επιλογή `.pdf`) και κουμπί `Αποθήκευση στον φάκελο documents/` μέσω `rag_engine.save_document(...)`.
2. **Λίστα αρχείων `documents/`:**
   - Κάθε αρχείο εμφανίζεται με ένδειξη `<N> chunks` ή `Εκκρεμεί`, checkbox επιλογής για συμμετοχή στη βάση και κουμπί `×` που καλεί `rag_engine.delete_document(name)`.
   - Εντοπίζει και προειδοποιεί για τυχόν ορφανά αρχεία στη `ChromaDB` που δεν υπάρχουν πλέον στον φάκελο `documents/`.
3. **Συγχρονισμός βάσης:**
   - Checkbox `Πλήρης επαναδημιουργία (Force Rebuild)`.
   - Κουμπί `Ενημέρωση / Χτίσιμο Βάσης` με ζωντανή μπάρα προόδου (`st.progress`) που καλεί `rag_engine.sync_database(...)` και αναφέρει πόσα αρχεία προστέθηκαν, αφαιρέθηκαν και διατηρήθηκαν.
4. **Ρυθμίσεις Αναζήτησης & Μοντέλου (expander):**
   - Επιλογή κύριου μοντέλου: `gemini-3.5-flash-lite`, `gemini-4-hydrogen`, `gemini-3.1-flash-lite`.
   - `Top-K`: slider `1` έως `10` (προεπιλογή `4`).
   - `Κατώφλι ομοιότητας (Threshold)`: slider `0.00` έως `0.90`, βήμα `0.05` (προεπιλογή `0.45`).
   - Περιορισμός αναζήτησης σε επιλεγμένα PDFs (`st.multiselect`).
   - Toggle `Hybrid Search (Vector + BM25)` (προεπιλογή `True`).
   - Toggle `Query Decomposition & Reranking` (προεπιλογή `True`).
5. **Καθαρισμός συνομιλίας:** Κουμπί που αδειάζει το `st.session_state.messages`.

### Κυρίως περιοχή (Chat)

- Τίτλος `Τοπική βάση RAG` και ένδειξη ενεργών PDFs και συνολικών chunks.
- Απόδοση ιστορικού μηνυμάτων με `st.chat_message` (Markdown, πίνακες, κώδικας, LaTeX).
- Πεδίο εισαγωγής `st.chat_input` που μετατρέπει το ιστορικό σε ζεύγη `(user, assistant)` και καλεί `rag_engine.ask_rag(...)` περνώντας όλες τις επιλεγμένες ρυθμίσεις από το sidebar.
