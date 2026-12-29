# ResearchLens

ResearchLens is a local Streamlit research assistant. It uses SQLite and
ChromaDB for storage, Sentence Transformers for retrieval, and Ollama for
planning and answer generation.

## Local configuration

Create or keep a project-root `.env` file with these settings:

```dotenv
LLM_PROVIDER=ollama
OLLAMA_MODEL=qwen3:4b
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_TIMEOUT=120
```

Keep `.env` out of source archives and version control. Start Ollama and make
sure the configured model is available before asking questions.

## Install and run

From the project root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
streamlit run app.py
```

The app stores uploaded PDFs in `uploads/`, relational records in
`database/researchlens.db`, and vectors in `database/chroma_db/`.

## Deployment notes

- The default Ollama URL is `http://localhost:11434`. In a hosted deployment,
  `localhost` refers to the app host, so set `OLLAMA_BASE_URL` to an Ollama
  service reachable from that host and make sure `qwen3:4b` is installed there.
- SQLite, ChromaDB, and uploaded PDFs are stored on the app filesystem. Use a
  persistent volume or equivalent before deploying where the filesystem is
  ephemeral.
- The app has no sign-in layer. Keep a demo containing private papers on a
  trusted network or put access control in front of the app before exposing it.

## Replacing source files

Stop the running Streamlit process, then extract the corrected source ZIP into
the existing project root and allow source files to be replaced. Keep the
existing `.env`, `uploads/`, `research_papers/`, SQLite database, and ChromaDB
directory in place. The ZIP intentionally excludes those local files.
