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
- `RESEARCHLENS_DATA_DIR` controls where SQLite, ChromaDB, and uploaded PDFs
  are stored. It defaults to the project root for local development.
- Render deployment configuration is in `render.yaml`. It attaches a disk at
  `/var/data` and enables a shared demo access code. Set both `OLLAMA_BASE_URL`
  and `RESEARCHLENS_ACCESS_PASSWORD` in Render before the service is usable.
- The Ollama endpoint must be reachable by Render and protected from public
  access. Do not expose an unauthenticated Ollama port to the internet.

## Render deployment

1. In Render, create a Blueprint from the `Mohammed-Suhaib19/ResearchLens`
   GitHub repository and select `render.yaml`.
2. Enter `OLLAMA_BASE_URL` for a secured, hosted Ollama endpoint with
   `qwen3:4b` already installed. The endpoint cannot be your computer's
   `localhost` address.
3. Set a long, unique `RESEARCHLENS_ACCESS_PASSWORD` and deploy. Share the
   resulting Render URL and access code only with the intended demo audience.
4. The first deploy installs the Python dependencies and downloads the
   embedding and reranker models. This can take several minutes.

Render's persistent disk keeps uploaded PDFs and the SQLite/Chroma indexes
across restarts. This deployment uses one service instance because the disk is
attached to that instance.

## Replacing source files

Stop the running Streamlit process, then extract the corrected source ZIP into
the existing project root and allow source files to be replaced. Keep the
existing `.env`, `uploads/`, `research_papers/`, SQLite database, and ChromaDB
directory in place. The ZIP intentionally excludes those local files.
