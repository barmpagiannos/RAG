from pathlib import Path

import streamlit as st

import rag_engine

st.set_page_config(
    page_title="Τοπική βάση RAG",
    layout="wide",
)

rag_engine.DOCUMENTS_DIR.mkdir(exist_ok=True)

# Αρχικοποίηση κατάστασης συνεδρίας (session state)
if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0


def list_local_pdfs() -> list[Path]:
    return rag_engine.list_documents()


def render_sources(
    sources: list[dict],
    model_used: str | None = None,
    retrieval_meta: dict | None = None,
) -> None:
    caption_parts = []
    if model_used:
        caption_parts.append(f"Μοντέλο απάντησης: `{model_used}`")
    if retrieval_meta:
        if retrieval_meta.get("is_exhaustive") and retrieval_meta.get("total_scanned") is not None:
            caption_parts.append(
                f"Πλήρης σάρωση: `{retrieval_meta['total_scanned']}` chunks "
                f"(`{retrieval_meta.get('total_matches', 0)}` εμφανίσεις)"
            )
        subs = retrieval_meta.get("sub_queries") or []
        if len(subs) > 1:
            caption_parts.append(f"Υπο-ερωτήματα: `{len(subs)}`")
    if caption_parts:
        st.caption(" | ".join(caption_parts))
    if not sources:
        return
    with st.expander(f"Πηγές που χρησιμοποιήθηκαν ({len(sources)})", expanded=False):
        subs = (retrieval_meta or {}).get("sub_queries") or []
        if len(subs) > 1:
            st.caption("Διάσπαση ερώτησης: " + " / ".join(f"«{s}»" for s in subs))
        for idx, ch in enumerate(sources, start=1):
            meta = ch.get("metadata", {})
            sim = ch.get("similarity", 0.0) * 100
            extra = []
            if ch.get("bm25_score", 0.0) > 0:
                extra.append(f"BM25: `{ch['bm25_score']:.2f}`")
            if ch.get("rerank_score") is not None:
                extra.append(f"Rerank: `{ch['rerank_score']:.1f}/10`")
            if ch.get("lexical_hits", 0) > 0:
                extra.append(f"Εμφανίσεις: `{ch['lexical_hits']}`")
            extra_str = (" | " + " | ".join(extra)) if extra else ""
            st.markdown(
                f"**{idx}. {meta.get('source', '?')}** — "
                f"Σελίδα `{meta.get('page', '?')}` | "
                f"Ενότητα: *{meta.get('section', '?')}* | "
                f"Ομοιότητα: `{sim:.1f}%`{extra_str} | Τύπος: `{meta.get('content_type', 'text')}`"
            )
            st.markdown(ch.get("text", ""))
            if idx < len(sources):
                st.divider()


# =============================================================================
# SIDEBAR: ΔΙΑΧΕΙΡΙΣΗ PDF & ΣΥΓΧΡΟΝΙΣΜΟΣ ΒΑΣΗΣ
# =============================================================================
with st.sidebar:
    st.header("Διαχείριση PDFs")

    # 1. Ανέβασμα νέων PDFs
    uploaded_files = st.file_uploader(
        "Ανέβασε αρχεία PDF",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"pdf_uploader_{st.session_state.uploader_key}",
    )
    if uploaded_files:
        if st.button("Αποθήκευση στον φάκελο documents/", use_container_width=True):
            saved_names = []
            for up in uploaded_files:
                saved_path = rag_engine.save_document(up.name, up.getbuffer().tobytes())
                saved_names.append(saved_path.name)
            st.session_state.uploader_key += 1
            st.success(f"Αποθηκεύτηκαν: {', '.join(saved_names)}")
            st.rerun()

    st.divider()

    # 2. Λίστα τοπικών PDFs & επιλογή ενεργών για τη βάση
    st.subheader("Αρχεία στον φάκελο documents/")
    local_pdfs = list_local_pdfs()
    indexed_sources = rag_engine.get_indexed_sources()

    selected_pdfs: list[Path] = []
    if not local_pdfs:
        st.info("Δεν υπάρχουν PDFs ακόμα. Ανέβασε ένα από πάνω!")
    else:
        for pdf_path in local_pdfs:
            name = pdf_path.name
            is_indexed = name in indexed_sources
            chunk_cnt = indexed_sources.get(name, 0)
            badge = f"{chunk_cnt} chunks" if is_indexed else "Εκκρεμεί"

            col_chk, col_del = st.columns([0.84, 0.16])
            with col_chk:
                checked = st.checkbox(
                    f"{name}  \n*{badge}*",
                    value=True,
                    key=f"chk_{name}",
                )
                if checked:
                    selected_pdfs.append(pdf_path)
            with col_del:
                if st.button("×", key=f"del_{name}", help=f"Διαγραφή {name} από τον φάκελο documents/ και τη βάση"):
                    rag_engine.delete_document(name)
                    st.rerun()

    # Προειδοποίηση αν υπάρχουν στη βάση PDFs που διαγράφηκαν από τον δίσκο
    orphan_sources = sorted(set(indexed_sources.keys()) - {p.name for p in local_pdfs})
    if orphan_sources:
        st.warning(
            "Υπάρχουν στη βάση PDFs που αφαιρέθηκαν από τον φάκελο: "
            + ", ".join(orphan_sources)
            + ". Πάτησε «Ενημέρωση / Χτίσιμο Βάσης» για καθαρισμό."
        )

    force_rebuild = st.checkbox(
        "Πλήρης επαναδημιουργία (Force Rebuild)",
        value=False,
        help="Διαγράφει και ξαναχτίζει όλα τα embeddings από την αρχή.",
    )

    if st.button(
        "Ενημέρωση / Χτίσιμο Βάσης",
        type="primary",
        use_container_width=True,
    ):
        progress_bar = st.progress(0.0)
        status_placeholder = st.empty()

        def on_progress(msg: str, frac: float) -> None:
            status_placeholder.caption(msg)
            progress_bar.progress(frac)

        try:
            summary = rag_engine.sync_database(
                selected_pdf_paths=selected_pdfs,
                force_rebuild=force_rebuild,
                progress_callback=on_progress,
            )
            progress_bar.empty()
            status_placeholder.empty()

            parts = []
            if summary["added"]:
                parts.append(f"Προστέθηκαν: {', '.join(summary['added'])}")
            if summary["removed"]:
                parts.append(f"Αφαιρέθηκαν: {', '.join(summary['removed'])}")
            if summary["kept"]:
                parts.append(f"Διατηρήθηκαν: {len(summary['kept'])}")
            st.success(
                f"Έτοιμο! Σύνολο στη βάση: {summary['total_chunks']} chunks."
                + (" | " + " • ".join(parts) if parts else "")
            )
            st.rerun()
        except Exception as exc:
            progress_bar.empty()
            st.error(f"Σφάλμα κατά τον συγχρονισμό: {exc}")

    st.divider()

    # 3. Ρυθμίσεις RAG
    with st.expander("Ρυθμίσεις Αναζήτησης & Μοντέλου", expanded=False):
        model_options = [
            "gemini-3.5-flash-lite",
            "gemini-4-hydrogen",
            "gemini-3.1-flash-lite",
        ]
        selected_model = st.selectbox(
            "Κύριο μοντέλο Gemini",
            options=model_options,
            index=0,
            help="Αν το κύριο μοντέλο έχει 503/φόρτο, γίνεται αυτόματο fallback στα υπόλοιπα.",
        )
        top_k = st.slider("Πλήθος αποσπασμάτων (Top-K)", min_value=1, max_value=10, value=4)
        min_similarity = st.slider(
            "Κατώφλι ομοιότητας (Threshold)",
            min_value=0.0,
            max_value=0.90,
            value=0.45,
            step=0.05,
        )
        active_db_sources = list(indexed_sources.keys())
        source_filter = st.multiselect(
            "Περιορισμός αναζήτησης σε συγκεκριμένα PDFs (προαιρετικό)",
            options=active_db_sources,
            default=[],
        )
        use_hybrid = st.checkbox(
            "Hybrid Search (Vector + BM25)",
            value=True,
            help="Συνδυάζει σημασιολογική αναζήτηση με BM25 (keywords) μέσω RRF.",
        )
        use_decomposition = st.checkbox(
            "Query Decomposition & Reranking",
            value=True,
            help="Διασπά σύνθετες ερωτήσεις, ανιχνεύει καθολικούς ελέγχους σε όλη τη βάση και κάνει rerank.",
        )

    if st.button("Καθαρισμός Συνομιλίας", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# =============================================================================
# ΚΥΡΙΩΣ ΠΕΡΙΟΧΗ: CHAT ΜΕ ΤΑ PDFs
# =============================================================================
st.title("Τοπική βάση RAG")

indexed_now = rag_engine.get_indexed_sources()
total_chunks = sum(indexed_now.values())
if indexed_now:
    st.caption(f"**{len(indexed_now)} PDF(s)** | **{total_chunks} chunks**")
else:
    st.warning(
        "Η βάση RAG είναι άδεια. Ανέβασε ένα PDF από την πλαϊνή μπάρα και πάτησε "
        "«Ενημέρωση / Χτίσιμο Βάσης»."
    )

# Εμφάνιση ιστορικού συνομιλίας
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_sources(
                msg.get("sources", []),
                msg.get("model_used"),
                msg.get("retrieval_meta"),
            )

# Εισαγωγή νέας ερώτησης
if prompt := st.chat_input("Ρώτησε οτιδήποτε για τα PDFs σου (Ελληνικά ή Αγγλικά)..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Μετατροπή ιστορικού σε λίστα (ερώτηση, απάντηση) για το rag_engine
    history_pairs: list[tuple[str, str]] = []
    msgs = st.session_state.messages[:-1]
    for i in range(0, len(msgs) - 1, 2):
        if msgs[i]["role"] == "user" and msgs[i + 1]["role"] == "assistant":
            history_pairs.append((msgs[i]["content"], msgs[i + 1]["content"]))

    with st.chat_message("assistant"):
        with st.spinner("Αναζήτηση στη βάση & σύνταξη απάντησης..."):
            try:
                result = rag_engine.ask_rag(
                    query=prompt,
                    history=history_pairs,
                    top_k=top_k,
                    min_similarity=min_similarity,
                    primary_model=selected_model,
                    source_filter=source_filter or None,
                    use_hybrid=use_hybrid,
                    use_query_decomposition=use_decomposition,
                    use_reranking=use_decomposition,
                )
                answer = result["answer"]
                model_used = result["model_used"]
                sources = result["sources"]
                retrieval_meta = result.get("retrieval_meta", {})
            except Exception as exc:
                answer = f"Προέκυψε σφάλμα κατά την κλήση στο Gemini API: `{exc}`"
                model_used = None
                sources = []
                retrieval_meta = {}

        st.markdown(answer)
        render_sources(sources, model_used, retrieval_meta)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "model_used": model_used,
            "sources": sources,
            "retrieval_meta": retrieval_meta,
        }
    )
