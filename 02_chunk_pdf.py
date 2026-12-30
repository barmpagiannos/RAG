import argparse
import json
import os
import random
import re
import time
from pathlib import Path

import pymupdf4llm
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

DOCUMENTS_DIR = Path("documents")
IMAGES_DIR = Path("extracted_images")
OUTPUT_CHUNKS_FILE = Path("chunks.json")
IMAGE_CACHE_FILE = Path("image_descriptions_cache.json")

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
VISION_MODEL = "gemini-4-hydrogen"


def clean_markdown(text: str) -> str:
    """Καθαρίζει περιττά σχόλια/ετικέτες εικόνων από το Markdown."""
    # Αφαιρούμε τα markdown links εικόνων ![](...) από το κείμενο (τις διαχειριζόμαστε ξεχωριστά)
    text = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", text)
    # Αφαιρούμε τα HTML comments που προσθέτει το pymupdf4llm για OCR τύπων
    text = re.sub(r"<!--\s*(Start|End) of picture text\s*-->", "", text)
    text = text.replace("<br>", " ")
    # Συμπτύσσουμε πολλαπλές κενές γραμμές σε το πολύ 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_into_semantic_blocks(md_text: str) -> list[dict]:
    """
    Χωρίζει το Markdown μιας σελίδας σε λογικά blocks:
    - 'heading': επικεφαλίδες (#, ##, ###)
    - 'table': ολόκληρους πίνακες Markdown (| ... |)
    - 'paragraph': κανονικές παραγράφους κειμένου
    Έτσι δεν κόβεται ποτέ ένας πίνακας ή μια επικεφαλίδα στα τυφλά.
    """
    lines = md_text.splitlines()
    blocks: list[dict] = []
    i = 0

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # 1. Εντοπισμός πίνακα Markdown (συνεχόμενες γραμμές που αρχίζουν με '|')
        if stripped.startswith("|"):
            table_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i].strip())
                i += 1
            blocks.append({"type": "table", "text": "\n".join(table_lines)})
            continue

        # 2. Εντοπισμός επικεφαλίδας Markdown
        if re.match(r"^#{1,6}\s+", stripped):
            clean_heading = re.sub(r"^#{1,6}\s+", "", stripped).replace("**", "").strip()
            blocks.append({"type": "heading", "text": stripped, "title": clean_heading})
            i += 1
            continue

        # 3. Κανονική παράγραφος (μαζεύουμε γραμμές μέχρι κενή γραμμή, πίνακα ή heading)
        para_lines = []
        while i < len(lines):
            cur = lines[i].strip()
            if not cur or cur.startswith("|") or re.match(r"^#{1,6}\s+", cur):
                break
            para_lines.append(cur)
            i += 1
        blocks.append({"type": "paragraph", "text": " ".join(para_lines)})

    return blocks


def split_large_table(table_text: str, max_chars: int) -> list[str]:
    """
    Αν ένας πίνακας είναι τεράστιος, τον σπάει ανά γραμμές,
    επαναλαμβάνοντας ΠΑΝΤΑ τις 2 γραμμές κεφαλίδας (headers + separator).
    """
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


def build_chunks_from_blocks(
    blocks: list[dict],
    source_name: str,
    page_num: int,
    initial_section: str,
) -> tuple[list[dict], str]:
    """
    Συνθέτει chunks από τα blocks μιας σελίδας, σεβόμενο το όριο CHUNK_SIZE
    και κρατώντας πάντα ακέραιους τους πίνακες και την τρέχουσα ενότητα.
    """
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
        # Για συνέχεια νοήματος (overlap), κρατάμε μόνο το τέλος της τελευταίας παραγράφου
        if not buffer_has_table and len(text) > CHUNK_OVERLAP:
            tail = text[-CHUNK_OVERLAP:]
            # Κόβουμε στο πρώτο κενό ώστε να μην σπάσουμε λέξη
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
            # Αν υπάρχει ήδη αρκετό κείμενο, κλείνουμε το chunk πριν τη νέα ενότητα
            if sum(len(x) for x in buffer) > CHUNK_SIZE // 2:
                flush_buffer()
                buffer = []  # Νέα ενότητα: καθαρό ξεκίνημα χωρίς overlap από την προηγούμενη
            current_section = block["title"]
            buffer.append(btext)
            continue

        if btype == "table":
            # Πίνακας: αν δεν χωράει μαζί με το προηγούμενο κείμενο, κλείνουμε το προηγούμενο chunk
            table_parts = split_large_table(btext, CHUNK_SIZE + 300)
            for part in table_parts:
                cur_len = sum(len(x) for x in buffer)
                if buffer and cur_len + len(part) > CHUNK_SIZE:
                    flush_buffer()
                    buffer = []
                buffer.append(part)
                buffer_has_table = True
                if len(part) > CHUNK_SIZE // 2:
                    flush_buffer()
                    buffer = []
            continue

        # Κανονική παράγραφος
        cur_len = sum(len(x) for x in buffer)
        if buffer and cur_len + len(btext) > CHUNK_SIZE:
            flush_buffer()

        buffer.append(btext)

    if buffer:
        # Μην αποθηκεύουμε σκέτο overlap fragment χωρίς νέο περιεχόμενο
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


def extract_picture_files_for_page(page_data: dict, pdf_path: Path, page_num: int) -> list[Path]:
    """
    Εντοπίζει μόνο τα αρχεία εικόνων που αντιστοιχούν σε πραγματικές εικόνες/διαγράμματα
    (class == 'picture' στα page_boxes, αγνοώντας τα inline formulas).
    """
    stem_safe = pdf_path.name.replace(" ", "_")
    picture_files = []
    for box in page_data.get("page_boxes", []):
        if box.get("class") == "picture":
            idx = box.get("index")
            candidate = IMAGES_DIR / f"{stem_safe}-{page_num:04d}-{idx:02d}.png"
            if candidate.exists():
                picture_files.append(candidate)
    return picture_files


def call_gemini_with_retry(func, max_retries: int = 5, base_delay: float = 2.0):
    """Εκτελεί κλήση API με εκθετική οπισθοχώρηση (exponential backoff + jitter) σε σφάλματα 503/429."""
    for attempt in range(max_retries + 1):
        try:
            return func()
        except errors.APIError as e:
            if e.code in (429, 500, 503, 504) and attempt < max_retries:
                wait = base_delay * (2**attempt) + random.uniform(0.2, 1.0)
                print(f"    Προσωρινό σφάλμα API ({e.code}). Επανάληψη σε {wait:.1f}s...")
                time.sleep(wait)
            else:
                raise


def describe_images_with_gemini(image_records: list[dict]) -> list[dict]:
    """
    Στέλνει τις εικόνες/διαγράμματα στο Gemini για να παράγει αναλυτικές
    περιγραφές, αποθηκεύοντας κάθε απάντηση σε τοπική cache (checkpointing).
    """
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Δεν βρέθηκε το GEMINI_API_KEY στο .env!")

    cache: dict[str, str] = {}
    if IMAGE_CACHE_FILE.exists():
        cache = json.loads(IMAGE_CACHE_FILE.read_text(encoding="utf-8"))

    client = genai.Client(api_key=api_key)
    image_chunks = []

    print(f"\nΠεριγραφή {len(image_records)} εικόνων με το Gemini ({VISION_MODEL})...")
    for i, rec in enumerate(image_records, start=1):
        img_path: Path = rec["image_path"]
        cache_key = img_path.name

        if cache_key in cache:
            print(f"  [{i}/{len(image_records)}] Από cache: {cache_key} (Σελ. {rec['page']})")
            description = cache[cache_key]
        else:
            img_bytes = img_path.read_bytes()
            prompt = (
                "Αυτή η εικόνα προέρχεται από εκπαιδευτικό PDF "
                f"(σελίδα {rec['page']}, ενότητα: '{rec['section']}').\n"
                "Περίγραψε αναλυτικά τι δείχνει (άξονες, καμπύλες, τιμές, σχήματα, σχέσεις και βασικό συμπέρασμα), "
                "ώστε ένα σύστημα αναζήτησης RAG να μπορεί να απαντήσει με ακρίβεια σε ερωτήσεις για αυτή την εικόνα."
            )
            print(f"  [{i}/{len(image_records)}] Ανάλυση {cache_key} (Σελ. {rec['page']})...")
            try:
                response = call_gemini_with_retry(
                    lambda: client.models.generate_content(
                        model=VISION_MODEL,
                        contents=[
                            types.Part.from_bytes(data=img_bytes, mime_type="image/png"),
                            prompt,
                        ],
                    )
                )
                description = (response.text or "").strip()
                if description:
                    cache[cache_key] = description
                    IMAGE_CACHE_FILE.write_text(
                        json.dumps(cache, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                time.sleep(0.5)
            except Exception as exc:
                print(f"    Παράλειψη {cache_key} λόγω σφάλματος: {exc}")
                continue

        if description:
            image_chunks.append(
                {
                    "text": f"[Περιγραφή Εικόνας - Σελίδα {rec['page']}]\n{description}",
                    "metadata": {
                        "source": rec["source"],
                        "page": rec["page"],
                        "section": rec["section"],
                        "content_type": "image_description",
                        "has_table": False,
                        "image_file": str(img_path),
                    },
                }
            )

    return image_chunks


def process_pdfs(describe_images: bool = False) -> None:
    pdf_files = sorted(DOCUMENTS_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"Δεν βρέθηκαν αρχεία PDF στον φάκελο '{DOCUMENTS_DIR}'.")
        return

    IMAGES_DIR.mkdir(exist_ok=True)
    all_chunks: list[dict] = []
    all_image_records: list[dict] = []
    total_pages = 0

    for pdf_path in pdf_files:
        print(f"\nΑνάγνωση PDF: {pdf_path.name}")
        pages = pymupdf4llm.to_markdown(
            str(pdf_path),
            page_chunks=True,
            header=False,
            footer=False,
            write_images=True,
            image_path=str(IMAGES_DIR),
        )
        total_pages += len(pages)
        current_section = "Εισαγωγή"

        for page_data in pages:
            page_num = page_data["metadata"]["page_number"]
            raw_md = page_data["text"]
            cleaned_md = clean_markdown(raw_md)
            blocks = split_into_semantic_blocks(cleaned_md)

            page_chunks, current_section = build_chunks_from_blocks(
                blocks=blocks,
                source_name=pdf_path.name,
                page_num=page_num,
                initial_section=current_section,
            )
            all_chunks.extend(page_chunks)

            # Εντοπίζουμε τις πραγματικές εικόνες/διαγράμματα της σελίδας
            pic_files = extract_picture_files_for_page(page_data, pdf_path, page_num)
            for pic in pic_files:
                all_image_records.append(
                    {
                        "source": pdf_path.name,
                        "page": page_num,
                        "section": current_section,
                        "image_path": pic,
                    }
                )

    if describe_images and all_image_records:
        img_chunks = describe_images_with_gemini(all_image_records)
        all_chunks.extend(img_chunks)

    # Δίνουμε μοναδικό ID σε κάθε chunk
    for idx, ch in enumerate(all_chunks, start=1):
        ch["id"] = f"chunk_{idx:04d}"

    OUTPUT_CHUNKS_FILE.write_text(
        json.dumps(all_chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Εκπαιδευτική σύνοψη αποτελεσμάτων
    text_count = sum(1 for c in all_chunks if c["metadata"]["content_type"] == "text")
    table_count = sum(1 for c in all_chunks if c["metadata"]["content_type"] == "table")
    img_desc_count = sum(
        1 for c in all_chunks if c["metadata"]["content_type"] == "image_description"
    )
    lengths = [len(c["text"]) for c in all_chunks]

    print("\n" + "=" * 60)
    print("ΣΥΝΟΨΗ ΣΤΑΔΙΟΥ 2 (CHUNKING)")
    print("=" * 60)
    print(f"PDF αρχεία:              {len(pdf_files)}")
    print(f"Συνολικές σελίδες:       {total_pages}")
    print(f"Εικόνες/διαγράμματα:     {len(all_image_records)} (αποθηκεύτηκαν στο '{IMAGES_DIR}/')")
    print(f"Συνολικά chunks:         {len(all_chunks)}")
    print(f"  - Κείμενο:             {text_count}")
    print(f"  - Με πίνακα Markdown:  {table_count}")
    print(f"  - Περιγραφές εικόνων:  {img_desc_count}")
    if lengths:
        print(
            f"Μέγεθος chunks (χαρακτ.): min={min(lengths)}, "
            f"avg={sum(lengths)//len(lengths)}, max={max(lengths)}"
        )
    print(f"Αποθηκεύτηκαν στο:       {OUTPUT_CHUNKS_FILE}")

    # Προεπισκόπηση ενδεικτικών chunks
    print("\n--- Δείγμα 1: Κανονικό Chunk Κειμένου ---")
    first_text = next((c for c in all_chunks if c["metadata"]["content_type"] == "text"), None)
    if first_text:
        print(f"ID: {first_text['id']} | Meta: {first_text['metadata']}")
        print(first_text["text"][:450] + ("..." if len(first_text["text"]) > 450 else ""))

    print("\n--- Δείγμα 2: Chunk με Πίνακα Markdown ---")
    first_table = next((c for c in all_chunks if c["metadata"]["has_table"]), None)
    if first_table:
        print(f"ID: {first_table['id']} | Meta: {first_table['metadata']}")
        print(first_table["text"][:600] + ("..." if len(first_table["text"]) > 600 else ""))
    else:
        print("Δεν βρέθηκαν πίνακες στα PDF.")

    if not describe_images and all_image_records:
        print(
            "\nΣημείωση: Εντοπίστηκαν εικόνες/διαγράμματα! "
            "Για να τις περιγράψει το Gemini και να μπουν στα chunks, τρέξε:\n"
            "  python 02_chunk_pdf.py --describe-images"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Στάδιο 2: Έξυπνος τεμαχισμός PDF για Semantic RAG")
    parser.add_argument(
        "--describe-images",
        action="store_true",
        help="Χρησιμοποιεί το Gemini API για περιγραφή των εξαγόμενων εικόνων/διαγραμμάτων.",
    )
    args = parser.parse_args()
    process_pdfs(describe_images=args.describe_images)
