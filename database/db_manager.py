import json
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.getenv("RESEARCHLENS_DATA_DIR", str(PROJECT_ROOT))).expanduser()
DATABASE_PATH = str(DATA_ROOT / "database" / "researchlens.db")


@contextmanager
def _connection():
    """Open a short lived connection with foreign keys enabled."""
    Path(DATABASE_PATH).parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 30000")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_database():
    """Create missing tables without altering existing user records."""
    with _connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_hash TEXT UNIQUE,
                original_name TEXT,
                file_path TEXT,
                title TEXT,
                author TEXT,
                subject TEXT,
                keywords TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                page_number INTEGER NOT NULL,
                text TEXT NOT NULL,
                FOREIGN KEY (document_id) REFERENCES documents(id),
                UNIQUE(document_id, chunk_index)
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS chunk_embeddings (
                chunk_id INTEGER PRIMARY KEY,
                embedding TEXT NOT NULL,
                model_name TEXT NOT NULL,
                FOREIGN KEY (chunk_id) REFERENCES chunks(id)
            )
        """)


def add_document(file_hash, original_name, file_path, metadata=None):
    """Register a PDF once; return True only when a new row was inserted."""
    metadata = metadata or {}
    fallback_title = Path(original_name or "Unknown paper").stem.strip()
    title = (metadata.get("title") or "").strip() or fallback_title or "Unknown paper"
    with _connection() as connection:
        cursor = connection.execute("""
            INSERT OR IGNORE INTO documents
            (file_hash, original_name, file_path, title, author, subject, keywords)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            str(file_hash),
            original_name or "",
            str(file_path),
            title,
            (metadata.get("author") or "").strip() or None,
            (metadata.get("subject") or "").strip() or None,
            (metadata.get("keywords") or "").strip() or None,
        ))
        return cursor.rowcount == 1


def get_all_documents():
    with _connection() as connection:
        return connection.execute(
            "SELECT * FROM documents ORDER BY id DESC"
        ).fetchall()


def get_documents_by_ids(document_ids):
    ids = sorted({int(value) for value in document_ids})
    if not ids:
        return []
    placeholders = ",".join("?" for _ in ids)
    with _connection() as connection:
        return connection.execute(
            f"SELECT * FROM documents WHERE id IN ({placeholders})", ids
        ).fetchall()


def get_document_by_hash(file_hash):
    with _connection() as connection:
        return connection.execute(
            "SELECT * FROM documents WHERE file_hash = ?", (str(file_hash),)
        ).fetchone()


def get_retrieval_records(document_ids=None):
    """Return chunk and citation metadata from SQLite, optionally scoped."""
    query = """
        SELECT chunks.id AS chunk_id, chunks.document_id, chunks.page_number,
               chunks.text, documents.title, documents.original_name AS filename
        FROM chunks
        JOIN documents ON chunks.document_id = documents.id
    """
    params = []
    if document_ids is not None:
        ids = sorted({int(value) for value in document_ids})
        if not ids:
            return []
        query += " WHERE chunks.document_id IN (" + ",".join("?" for _ in ids) + ")"
        params.extend(ids)
    query += " ORDER BY chunks.document_id, chunks.chunk_index"
    with _connection() as connection:
        return connection.execute(query, params).fetchall()


def save_chunks(file_hash, chunks):
    """Insert missing chunks and return the actual number newly inserted."""
    with _connection() as connection:
        document = connection.execute(
            "SELECT id FROM documents WHERE file_hash = ?", (str(file_hash),)
        ).fetchone()
        if document is None:
            raise ValueError("Document not found in database.")

        before = connection.total_changes
        records = []
        for index, chunk in enumerate(chunks, start=1):
            text = str(chunk.get("text", "")).strip()
            if not text:
                continue
            page_number = int(chunk.get("page_number", 0))
            if page_number < 1:
                raise ValueError("Chunk page_number must be a positive integer.")
            records.append((int(document["id"]), index, page_number, text))

        connection.executemany("""
            INSERT OR IGNORE INTO chunks
            (document_id, chunk_index, page_number, text)
            VALUES (?, ?, ?, ?)
        """, records)
        return connection.total_changes - before


def get_chunks(document_id):
    with _connection() as connection:
        return connection.execute("""
            SELECT * FROM chunks WHERE document_id = ? ORDER BY chunk_index ASC
        """, (int(document_id),)).fetchall()


def get_unembedded_chunks(file_hash):
    with _connection() as connection:
        return connection.execute("""
            SELECT chunks.id, chunks.text
            FROM chunks
            JOIN documents ON chunks.document_id = documents.id
            LEFT JOIN chunk_embeddings ON chunks.id = chunk_embeddings.chunk_id
            WHERE documents.file_hash = ? AND chunk_embeddings.chunk_id IS NULL
            ORDER BY chunks.chunk_index
        """, (str(file_hash),)).fetchall()


def get_chunks_with_embeddings(file_hash):
    with _connection() as connection:
        return connection.execute("""
            SELECT chunks.id, chunks.document_id, chunks.page_number, chunks.text,
                   chunk_embeddings.embedding, chunk_embeddings.model_name
            FROM chunks
            JOIN documents ON chunks.document_id = documents.id
            JOIN chunk_embeddings ON chunks.id = chunk_embeddings.chunk_id
            WHERE documents.file_hash = ?
            ORDER BY chunks.chunk_index
        """, (str(file_hash),)).fetchall()


def save_embeddings(embedding_records, model_name):
    records = []
    for chunk_id, embedding in embedding_records:
        values = embedding.tolist() if hasattr(embedding, "tolist") else list(embedding)
        records.append((
            int(chunk_id),
            json.dumps([float(value) for value in values]),
            str(model_name),
        ))
    if not records:
        return 0

    with _connection() as connection:
        connection.executemany("""
            INSERT OR REPLACE INTO chunk_embeddings (chunk_id, embedding, model_name)
            VALUES (?, ?, ?)
        """, records)
    return len(records)


def get_embedding_count(document_id):
    with _connection() as connection:
        row = connection.execute("""
            SELECT COUNT(*)
            FROM chunk_embeddings
            JOIN chunks ON chunk_embeddings.chunk_id = chunks.id
            WHERE chunks.document_id = ?
        """, (int(document_id),)).fetchone()
        return int(row[0])


def get_total_embedding_count():
    with _connection() as connection:
        row = connection.execute("SELECT COUNT(*) FROM chunk_embeddings").fetchone()
        return int(row[0])
