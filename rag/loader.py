"""Step 1 and 2: read the PDF and split its text into overlapping chunks."""
import re
import unicodedata
from bisect import bisect_right
from collections import Counter

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from . import config

SECTION = re.compile(r"^(\d{1,2}\.\d{1,2})\s+([A-Z][^\n]{3,80})$", re.M)


class PdfError(ValueError):
    """The PDF cannot be used. The message is shown to the user."""


def read_pages(source) -> list[str]:
    """Return the cleaned text of every page. `source` is a path or a file object."""
    try:
        reader = PdfReader(source)
        if reader.is_encrypted and not reader.decrypt(""):
            raise PdfError("This PDF is protected with a password.")
        pages = [page.extract_text() or "" for page in reader.pages]
    except PdfError:
        raise
    except Exception as error:
        raise PdfError(f"This file could not be read as a PDF ({type(error).__name__}).") from error

    # NFKC turns ligatures and mathematical letters into normal characters.
    pages = [unicodedata.normalize("NFKC", page).replace("\x00", "") for page in pages]
    pages = _drop_repeated_lines(pages)
    if sum(len(page.strip()) for page in pages) < 200:
        raise PdfError("No text was found. The PDF is probably a scan and needs OCR first.")
    return pages


def _drop_repeated_lines(pages: list[str]) -> list[str]:
    """Remove running headers and footers: first/last lines repeated on most pages."""
    if len(pages) < 4:
        return pages

    def key(line: str) -> str:
        return re.sub(r"\d+", "#", line.strip())

    split = [page.strip().split("\n") for page in pages]
    counts = Counter()
    for lines in split:
        counts.update({key(lines[0]), key(lines[-1])})
    repeated = {k for k, n in counts.items() if k and n > len(pages) / 2}
    cleaned = []
    for lines in split:
        if lines and key(lines[0]) in repeated:
            lines = lines[1:]
        if lines and key(lines[-1]) in repeated:
            lines = lines[:-1]
        cleaned.append("\n".join(lines))
    return cleaned


def split_pages(pages: list[str], size=config.CHUNK_SIZE, overlap=config.CHUNK_OVERLAP) -> list[Document]:
    """Split the whole chapter, then work out the page and section of every chunk.

    The pages are joined first, so a paragraph that continues on the next page stays together.
    """
    starts, text = [], ""
    for page in pages:
        starts.append(len(text))
        text += page + "\n"
    sections = [(m.start(), f"{m[1]} {m[2].strip()}") for m in SECTION.finditer(text)]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap, add_start_index=True,
        # Sentences first, so chunks begin and end cleanly and one or two sentences can be shared.
        separators=[r"(?<=[.!?:])\s+(?=[A-Z0-9“(])", r"\n", r" ", r""], is_separator_regex=True,
    )
    chunks = splitter.create_documents([text])
    for number, chunk in enumerate(chunks, 1):
        start = chunk.metadata["start_index"]
        end = start + len(chunk.page_content) - 1
        before = [title for position, title in sections if position <= start]
        chunk.metadata = {
            "chunk": number,
            "start": start,
            "page": bisect_right(starts, start),
            "page_end": bisect_right(starts, end),
            "section": before[-1] if before else "",
        }
    return chunks
