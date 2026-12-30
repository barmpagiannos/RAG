# 05_rag_chat.py

Πρόγραμμα του Σταδίου 5 που υλοποιεί πλήρη διαδραστική συνομιλία RAG στο τερματικό. Συνδυάζει ανάκτηση `Top-K` από τη `ChromaDB` με κατώφλι ομοιότητας, αυστηρές οδηγίες γείωσης (grounding), μνήμη συνομιλίας, παραπομπές πηγών και αυτόματο fallback μοντέλων σε σφάλματα διαθεσιμότητας.

## Σύνοψη

| Χαρακτηριστικό | Τιμή |
| --- | --- |
| Στάδιο | 5 — Πλήρης αγωγός RAG (CLI Chat) |
| Είσοδος | `chroma_db/`, `.env`, ερωτήσεις χρήστη |
| Έξοδος | Τεκμηριωμένη απάντηση με παραπομπές και λίστα πηγών |
| Μοντέλο Embeddings | `gemini-embedding-001` (`RETRIEVAL_QUERY`) |
| Κύριο μοντέλο Chat | `gemini-4-hydrogen` (`temperature=0.2`) |
| Fallback chain | `gemini-4-hydrogen` -> `gemini-3.5-flash-lite` -> `gemini-3.1-flash-lite` |
| Εξαρτήσεις | `chromadb`, `google-genai`, `python-dotenv` |

## Εκτέλεση

Βασική εκκίνηση:

```powershell
python 05_rag_chat.py
```

Με επιλογή μοντέλου, `Top-K`, threshold και προβολή context:

```powershell
python 05_rag_chat.py --model gemini-3.5-flash-lite --top-k 5 --threshold 0.45 --show-context
```

## Ορίσματα CLI και εντολές

| Όρισμα | Προεπιλογή | Περιγραφή |
| --- | --- | --- |
| `--top-k` | `4` | Μέγιστο πλήθος αποσπασμάτων προς ανάκτηση |
| `--threshold` | `0.45` | Ελάχιστο Cosine Similarity για αποδοχή αποσπάσματος |
| `--model` | `gemini-4-hydrogen` | Κύριο μοντέλο Gemini για παραγωγή απάντησης |
| `--show-context` | `False` | Εμφανίζει προεπισκόπηση των αποσπασμάτων πριν την απάντηση |

Διαδραστικές εντολές:

- `clear` ή `καθαρισμός`: Καθαρίζει το ιστορικό συνομιλίας.
- `exit`, `quit`, `q` ή `έξοδος`: Τερματίζει το πρόγραμμα.

## Σταθερές ρυθμίσεων

- `DEFAULT_TOP_K = 4`
- `DEFAULT_MIN_SIMILARITY = 0.45`
- `MAX_HISTORY_TURNS = 4` (διατηρούνται οι 4 πιο πρόσφατοι γύροι ερώτησης/απάντησης)
- `SYSTEM_INSTRUCTION`: Υποχρεώνει το μοντέλο να απαντά στη γλώσσα του χρήστη, αποκλειστικά από τα παρεχόμενα αποσπάσματα, να δηλώνει ρητά όταν δεν υπάρχει επαρκής πληροφορία, να αναφέρει πηγές (σελίδα/ενότητα) και να αποδίδει με ακρίβεια πίνακες/αριθμούς.

## Συναρτήσεις

- `call_with_retry(func, max_retries=5, base_delay=2.0)`: Wrapper ανθεκτικότητας με exponential backoff + jitter για `429`, `500`, `503`, `504`.
- `retrieve_chunks(genai_client, collection, query, top_k, min_similarity)`: Υπολογίζει embedding ερωτήματος, ανακτά `top_k` εγγραφές από τη `ChromaDB` και φιλτράρει όσες έχουν `similarity >= min_similarity`.
- `build_augmented_prompt(query, chunks, history)`: Δημιουργεί το ενιαίο prompt με ενότητες ιστορικού, αποσπασμάτων (με ID, αρχείο, σελίδα, ενότητα, ομοιότητα) και τρέχουσας ερώτησης.
- `generate_answer(genai_client, augmented_prompt, primary_model)`: Καλεί το κύριο μοντέλο και, σε σφάλματα `404/429/500/503/504`, μεταβαίνει αυτόματα στα εφεδρικά μοντέλα της `FALLBACK_MODELS`. Επιστρέφει `(answer, model_used)`.
- `main()`: Αρχικοποιεί clients και συλλογή, διαχειρίζεται τον διαδραστικό βρόχο, εμπλουτίζει σύντομα follow-ups (`<= 5` λέξεις) με την προηγούμενη ερώτηση για καλύτερη ανάκτηση και εκτυπώνει την απάντηση με τις πηγές.
