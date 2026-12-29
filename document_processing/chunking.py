def create_chunks(pages, chunk_size=1000, overlap=200):
    """Split page text into bounded, overlapping chunks without crossing pages."""
    if not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if not isinstance(overlap, int) or overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size.")

    chunks = []
    for page in pages:
        if not isinstance(page, dict):
            continue
        text = page.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        page_number = int(page.get("page_number", 0))
        if page_number < 1:
            raise ValueError("Each page must have a positive page_number.")

        text = text.strip()
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            if end < len(text):
                boundary = text.rfind(" ", start + chunk_size // 2, end)
                if boundary > start:
                    end = boundary
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({"page_number": page_number, "text": chunk_text})
            if end >= len(text):
                break
            next_start = max(start + 1, end - overlap)
            while next_start < len(text) and text[next_start].isspace():
                next_start += 1
            start = next_start
    return chunks
