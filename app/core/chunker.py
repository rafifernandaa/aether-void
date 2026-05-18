import re
import uuid
from typing import List, Dict, Any
from pathlib import Path


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> List[str]:
    """Split text into overlapping chunks."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    chunks, current, current_len = [], [], 0
    for sentence in sentences:
        wc = len(sentence.split())
        if current_len + wc > chunk_size and current:
            chunks.append(" ".join(current))
            # Keep overlap
            overlap_words = " ".join(current).split()[-overlap:]
            current = [" ".join(overlap_words)]
            current_len = len(overlap_words)
        current.append(sentence)
        current_len += wc
    if current:
        chunks.append(" ".join(current))
    return [c for c in chunks if len(c.strip()) > 60]


def extract_pdf(file_bytes: bytes, filename: str) -> List[Dict[str, Any]]:
    """Extract text chunks from PDF with page metadata."""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        raise RuntimeError("PyMuPDF not installed. Run: pip install pymupdf")

    doc = fitz.open(stream=file_bytes, filetype="pdf")
    chunks_out = []

    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text").strip()
        if not text:
            continue
        for chunk in chunk_text(text):
            chunks_out.append({
                "chunk_id": str(uuid.uuid4()),
                "text": chunk,
                "filename": filename,
                "page": page_num,
                "section": None,
            })

    doc.close()
    return chunks_out


def extract_epub(file_bytes: bytes, filename: str) -> List[Dict[str, Any]]:
    """Extract text chunks from EPUB with chapter metadata."""
    try:
        import ebooklib
        from ebooklib import epub
        from bs4 import BeautifulSoup
        import io
    except ImportError:
        raise RuntimeError("ebooklib/beautifulsoup4 not installed.")

    import io
    book = epub.read_epub(io.BytesIO(file_bytes))
    chunks_out = []

    for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
        soup = BeautifulSoup(item.get_content(), "html.parser")

        # Try to extract section heading
        heading = None
        for tag in ["h1", "h2", "h3"]:
            el = soup.find(tag)
            if el:
                heading = el.get_text(strip=True)
                break

        text = soup.get_text(separator=" ", strip=True)
        text = re.sub(r'\s+', ' ', text).strip()

        if not text:
            continue

        for chunk in chunk_text(text):
            chunks_out.append({
                "chunk_id": str(uuid.uuid4()),
                "text": chunk,
                "filename": filename,
                "page": None,
                "section": heading,
            })

    return chunks_out


def extract_txt(file_bytes: bytes, filename: str) -> List[Dict[str, Any]]:
    """Extract text chunks from plain text file."""
    text = file_bytes.decode("utf-8", errors="ignore")
    chunks_out = []
    for chunk in chunk_text(text):
        chunks_out.append({
            "chunk_id": str(uuid.uuid4()),
            "text": chunk,
            "filename": filename,
            "page": None,
            "section": None,
        })
    return chunks_out


def extract_file(file_bytes: bytes, filename: str) -> List[Dict[str, Any]]:
    """Route to correct extractor based on file extension."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return extract_pdf(file_bytes, filename)
    elif ext == ".epub":
        return extract_epub(file_bytes, filename)
    elif ext in (".txt", ".md"):
        return extract_txt(file_bytes, filename)
    else:
        raise ValueError(f"Unsupported file type: {ext}")
