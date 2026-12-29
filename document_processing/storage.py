import hashlib
import os
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.getenv("RESEARCHLENS_DATA_DIR", str(PROJECT_ROOT))).expanduser()
UPLOAD_DIRECTORY = DATA_ROOT / "uploads"


def save_uploaded_pdf(uploaded_file):
    """Persist uploads by content hash and return a stable absolute path."""
    if uploaded_file is None:
        raise ValueError("No uploaded PDF was provided.")
    file_data = uploaded_file.getvalue()
    if not file_data:
        raise ValueError("The uploaded PDF is empty.")

    file_hash = hashlib.sha256(file_data).hexdigest()
    UPLOAD_DIRECTORY.mkdir(parents=True, exist_ok=True)
    destination = UPLOAD_DIRECTORY / f"{file_hash}.pdf"
    if destination.exists():
        if destination.stat().st_size != len(file_data):
            raise OSError("An existing upload file does not match its content hash.")
        return str(destination)

    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=UPLOAD_DIRECTORY, prefix=f".{file_hash}.", delete=False
        ) as temporary:
            temporary.write(file_data)
            temporary_path = Path(temporary.name)
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return str(destination)
