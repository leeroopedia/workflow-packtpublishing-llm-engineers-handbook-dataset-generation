"""Document chunking utilities for creating appropriately-sized extracts."""

from src.data.documents import CleanedDocument


def chunk_text(text: str, min_length: int = 1000, max_length: int = 2000) -> list[str]:
    """Split text into chunks within the specified length range.

    Splits on sentence boundaries (periods followed by spaces) to produce
    chunks that are between min_length and max_length characters. The last
    chunk may be shorter than min_length if insufficient text remains.

    Args:
        text: The text to chunk.
        min_length: Minimum desired chunk length in characters.
        max_length: Maximum allowed chunk length in characters.

    Returns:
        List of text chunks.
    """
    if len(text) <= max_length:
        return [text] if len(text) >= min_length else ([text] if text.strip() else [])

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + max_length, len(text))

        if end < len(text):
            # Try to break at a sentence boundary
            break_point = text.rfind(". ", start + min_length, end)
            if break_point != -1:
                end = break_point + 1
            else:
                # Fall back to space boundary
                break_point = text.rfind(" ", start + min_length, end)
                if break_point != -1:
                    end = break_point

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end

    return chunks


def extract_substrings(
    documents: list[CleanedDocument],
    min_length: int = 1000,
    max_length: int = 2000,
) -> list[CleanedDocument]:
    """Split documents into smaller extracts suitable for prompt generation.

    Each document is chunked into pieces of min_length to max_length characters.
    Each chunk becomes a new CleanedDocument that inherits metadata from the
    original but contains only the chunked content.

    Args:
        documents: Documents to chunk.
        min_length: Minimum extract length in characters.
        max_length: Maximum extract length in characters.

    Returns:
        List of CleanedDocument instances, one per extract.
    """
    extracts = []
    for document in documents:
        chunks = chunk_text(document.content, min_length, max_length)
        for chunk in chunks:
            subdocument = document.model_copy()
            subdocument.content = chunk
            extracts.append(subdocument)

    return extracts
