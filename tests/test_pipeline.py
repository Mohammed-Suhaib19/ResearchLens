import io
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf

import database.db_manager as db
import vector_store.chroma_manager as chroma
from agentic_rag import run_agentic_rag, validate_citations
from document_processing.chunking import create_chunks
from document_processing.pdf_extractor import extract_pdf_metadata, extract_text_from_pdf
from document_processing.storage import save_uploaded_pdf
from embeddings.embedding_manager import generate_embeddings_for_file
from retrieval.bm25_search import bm25_search
from retrieval.hybrid_search import hybrid_search
from retrieval.reranker import rerank_results
from retrieval.semantic_search import semantic_search


class Upload:
    def __init__(self, data, name="paper.pdf"):
        self.data = data
        self.name = name
        self.size = len(data)

    def getvalue(self):
        return self.data


class FakeModel:
    TERMS = ("climate", "policy", "retrieval", "irrelevant")

    def encode(self, values, **_kwargs):
        if isinstance(values, str):
            values = [values]
            single = True
        else:
            single = False
        vectors = []
        for value in values:
            lower = value.casefold()
            vectors.append([float(lower.count(term)) for term in self.TERMS] + [1.0])
        return vectors[0] if single else vectors


class FakeCollection:
    def __init__(self):
        self.rows = {}

    def count(self):
        return len(self.rows)

    def upsert(self, ids, embeddings, documents, metadatas):
        for values in zip(ids, embeddings, documents, metadatas):
            key, vector, text, metadata = values
            self.rows[str(key)] = (list(vector), text, dict(metadata))

    def get(self, where=None, include=None):
        rows = [(key, value) for key, value in self.rows.items() if self._matches(value[2], where)]
        return {"ids": [key for key, _ in rows], "metadatas": [value[2] for _, value in rows]}

    def query(self, query_embeddings, n_results, include, where=None):
        query = query_embeddings[0]
        scored = []
        for key, (vector, text, metadata) in self.rows.items():
            if not self._matches(metadata, where):
                continue
            dot = sum(a * b for a, b in zip(query, vector))
            norm = math.sqrt(sum(a * a for a in query) * sum(b * b for b in vector))
            distance = 1.0 - (dot / norm if norm else 0.0)
            scored.append((distance, key, text, metadata))
        scored.sort(key=lambda item: item[0])
        selected = scored[:n_results]
        return {
            "ids": [[item[1] for item in selected]],
            "documents": [[item[2] for item in selected]],
            "metadatas": [[item[3] for item in selected]],
            "distances": [[item[0] for item in selected]],
        }

    @staticmethod
    def _matches(metadata, where):
        if not where:
            return True
        for key, expected in where.items():
            if isinstance(expected, dict) and "$in" in expected:
                if metadata.get(key) not in expected["$in"]:
                    return False
            elif metadata.get(key) != expected:
                return False
        return True


class FakeReranker:
    def predict(self, pairs):
        return [float(pair[1].casefold().count("climate")) for pair in pairs]


def make_pdf(text):
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), text)
    return document.tobytes()


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.old_db_path = db.DATABASE_PATH
        self.old_collection = chroma.collection
        db.DATABASE_PATH = str(Path(self.temp.name) / "test.db")
        self.collection = FakeCollection()
        chroma.collection = self.collection
        db.initialize_database()

    def tearDown(self):
        db.DATABASE_PATH = self.old_db_path
        chroma.collection = self.old_collection
        self.temp.cleanup()

    def test_pdf_storage_chunking_and_database(self):
        upload = Upload(make_pdf("Climate policy evidence for research."), "climate.pdf")
        with patch("document_processing.storage.UPLOAD_DIRECTORY", Path(self.temp.name) / "uploads"):
            stored_path = save_uploaded_pdf(upload)
            self.assertTrue(Path(stored_path).is_file())
            self.assertEqual(Path(stored_path).read_bytes(), upload.data)

        pages = extract_text_from_pdf(upload)
        metadata = extract_pdf_metadata(upload)
        self.assertEqual(pages[0]["page_number"], 1)
        self.assertIn("Climate policy", pages[0]["text"])
        self.assertIsInstance(metadata, dict)

        chunks = create_chunks(pages, chunk_size=24, overlap=5)
        self.assertTrue(chunks)
        self.assertEqual(db.add_document("hash-one", upload.name, stored_path, metadata), True)
        self.assertEqual(db.add_document("hash-one", upload.name, stored_path, metadata), False)
        self.assertEqual(db.save_chunks("hash-one", chunks), len(chunks))
        self.assertEqual(db.save_chunks("hash-one", chunks), 0)
        self.assertEqual(len(db.get_chunks(1)), len(chunks))

    def test_embedding_sync_and_retrieval_pipeline(self):
        documents = [
            ("hash-climate", "climate.pdf", "Climate policy evidence improves research retrieval."),
            ("hash-noise", "noise.pdf", "Irrelevant gardening notes and unrelated material."),
        ]
        model = FakeModel()
        for file_hash, filename, text in documents:
            db.add_document(file_hash, filename, filename, {"title": filename[:-4]})
            db.save_chunks(file_hash, [{"page_number": 1, "text": text}])
            self.assertEqual(generate_embeddings_for_file(file_hash, model), 1)

        self.assertEqual(chroma.get_vector_count(), 2)
        self.assertEqual(chroma.count_embeddings_for_file("hash-climate"), 1)
        semantic = semantic_search("climate policy", model, top_k=2)
        keyword = bm25_search("climate policy", top_k=2)
        hybrid = hybrid_search("climate policy", model, top_k=2)
        reranked = rerank_results("climate policy", hybrid, FakeReranker(), top_k=2)
        self.assertTrue(semantic)
        self.assertTrue(keyword)
        self.assertTrue(reranked)
        self.assertEqual(reranked[0]["filename"], "climate.pdf")
        scoped = semantic_search("climate policy", model, document_ids=[1])
        self.assertTrue(all(item["document_id"] == 1 for item in scoped))

        llm_json = [
            {"query_type": "fact_lookup", "subqueries": ["climate policy"], "document_ids": [1]},
            {"sufficient": True, "reason": "The passage directly addresses the question."},
            {"faithful": True, "reason": "The response matches the cited evidence.", "unsupported_claims": []},
        ]
        with patch("agentic_rag.generate_json", side_effect=llm_json), patch(
            "agentic_rag.generate_text", return_value="The paper discusses climate policy. [S1]"
        ):
            response = run_agentic_rag("What does climate.pdf say about climate policy?", model, FakeReranker())
        self.assertEqual(response["query_type"], "fact_lookup")
        self.assertEqual(response["document_filter"], [1])
        self.assertEqual(response["citation_validation"]["valid"], True)
        self.assertEqual(response["faithfulness_evaluation"]["status"], "passed")

    def test_invalid_citations_are_removed(self):
        answer, validation = validate_citations(
            "Supported [S1], invented [S9].", [{"source_id": "S1"}]
        )
        self.assertNotIn("[S9]", answer)
        self.assertEqual(validation["invalid_citations"], ["S9"])


if __name__ == "__main__":
    unittest.main()
