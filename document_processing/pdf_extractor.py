import pymupdf


def _read_pdf(uploaded_file):
    if uploaded_file is None:
        raise ValueError("No PDF was provided.")
    data = uploaded_file.getvalue()
    if not data:
        raise ValueError("The PDF is empty.")
    try:
        return pymupdf.open(stream=data, filetype="pdf")
    except Exception as error:
        raise ValueError("The uploaded file could not be opened as a PDF.") from error


def extract_text_from_pdf(uploaded_file):
    """Extract non-empty pages, retaining the original one-based PDF numbers."""
    document = _read_pdf(uploaded_file)
    try:
        pages = []
        for page_number, page in enumerate(document, start=1):
            page_text = page.get_text("text").strip()
            if page_text:
                pages.append({"page_number": page_number, "text": page_text})
        return pages
    finally:
        document.close()


def extract_pdf_metadata(uploaded_file):
    document = _read_pdf(uploaded_file)
    try:
        metadata = document.metadata or {}
        return {
            "title": (metadata.get("title") or "").strip() or None,
            "author": (metadata.get("author") or "").strip() or None,
            "subject": (metadata.get("subject") or "").strip() or None,
            "keywords": (metadata.get("keywords") or "").strip() or None,
            "creation_date": metadata.get("creationDate"),
            "modification_date": metadata.get("modDate"),
        }
    finally:
        document.close()
