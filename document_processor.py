
from pathlib import Path

from docx import Document
from pypdf import PdfReader


def extract_pdf(file_path):
    """Extract text from a PDF while preserving page numbers."""
    extracted = []

    reader = PdfReader(file_path)

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            extracted.append({
                "text": text.strip(),
                "page": page_number
            })

    return extracted


def extract_docx(file_path):
    """Extract text from a Word document."""
    document = Document(file_path)

    text = "\n".join(
        paragraph.text
        for paragraph in document.paragraphs
        if paragraph.text.strip()
    )

    return [{"text": text, "page": None}] if text.strip() else []


def extract_txt(file_path):
    """Extract text from a plain text file."""
    text = Path(file_path).read_text(
        encoding="utf-8",
        errors="replace"
    )

    return [{"text": text, "page": None}] if text.strip() else []


def chunk_text(text, chunk_size=180, chunk_overlap=30):
    """Split text into overlapping word-based chunks."""

    if chunk_overlap >= chunk_size:
        raise ValueError(
            "Chunk overlap must be smaller than chunk size."
        )

    words = text.split()
    chunks = []

    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))

        chunk = " ".join(words[start:end]).strip()

        if chunk:
            chunks.append(chunk)

        if end == len(words):
            break

        start = end - chunk_overlap

    return chunks


def process_uploaded_files(file_paths):
    """
    Extract and chunk uploaded documents.

    Returns:
        A list of dictionaries containing:
        text, source, and page metadata.
    """

    if not file_paths:
        raise ValueError("Please upload at least one document.")

    if isinstance(file_paths, (str, Path)):
        file_paths = [file_paths]

    processed_documents = []
    supported_extensions = {".pdf", ".txt", ".docx"}

    for file_path in file_paths:
        path = Path(file_path)
        extension = path.suffix.lower()

        if extension not in supported_extensions:
            continue

        if extension == ".pdf":
            pages = extract_pdf(path)

        elif extension == ".docx":
            pages = extract_docx(path)

        else:
            pages = extract_txt(path)

        for page_data in pages:
            chunks = chunk_text(page_data["text"])

            for chunk_number, chunk in enumerate(chunks, start=1):
                processed_documents.append({
                    "text": chunk,
                    "source": path.name,
                    "page": page_data["page"],
                    "chunk": chunk_number
                })

    if not processed_documents:
        raise ValueError(
            "No readable text was found in the uploaded documents."
        )

    return processed_documents
