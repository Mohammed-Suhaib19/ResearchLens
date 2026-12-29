"""Safe, isolated database smoke test; never writes to the project database."""

import tempfile
from pathlib import Path

import database.db_manager as db


def main():
    original_path = db.DATABASE_PATH
    try:
        with tempfile.TemporaryDirectory() as temporary_directory:
            db.DATABASE_PATH = str(Path(temporary_directory) / "smoke-test.db")
            db.initialize_database()
            inserted = db.add_document(
                "temporary-test-hash",
                "test_paper.pdf",
                str(Path(temporary_directory) / "test_paper.pdf"),
                {"title": "Database smoke test"},
            )
            assert inserted is True
            assert len(db.get_all_documents()) == 1
            print("Isolated database smoke test passed.")
    finally:
        db.DATABASE_PATH = original_path


if __name__ == "__main__":
    main()
