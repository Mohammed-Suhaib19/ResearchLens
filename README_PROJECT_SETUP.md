# ResearchLens

ResearchLens is a Streamlit research assistant. It uses SQLite and ChromaDB
for storage, Sentence Transformers for retrieval, and supports Ollama or the
Gemini API for planning and answer generation.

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

- Local development defaults to Ollama at `http://localhost:11434`.
- `RESEARCHLENS_DATA_DIR` controls where SQLite, ChromaDB, and uploaded PDFs
  are stored. It defaults to the project root for local development.
- Streamlit Community Cloud can host the demo without a hosting charge. Set
  `LLM_PROVIDER = "gemini"`, `GEMINI_API_KEY`, and
  `RESEARCHLENS_ACCESS_PASSWORD` in the app's Secrets settings.
- The free Gemini API tier has model and quota limits. Review Google's current
  terms before sending research content; free-tier content may be used to
  improve Google's products.
- Streamlit Community Cloud does not guarantee that local files persist. The
  uploaded PDFs, SQLite records, and Chroma index may need to be re-created
  after an app restart.

## Streamlit Community Cloud deployment

1. Open [share.streamlit.io](https://share.streamlit.io/) and sign in with
   GitHub.
2. Create an app from `Mohammed-Suhaib19/ResearchLens`, branch `main`, file
   `app.py`.
3. In the app's Settings → Secrets, add:

   ```toml
   RESEARCHLENS_REQUIRE_ACCESS = "true"
   RESEARCHLENS_ACCESS_PASSWORD = "choose-a-long-private-demo-code"
   LLM_PROVIDER = "gemini"
   GEMINI_API_KEY = "paste-your-key-here"
   GEMINI_MODEL = "gemini-3.5-flash-lite"
   ```

4. Save the secrets and restart the app if it does not restart automatically.
   Share the resulting `streamlit.app` URL and access code with the demo
   audience.

Create a Gemini API key in [Google AI Studio](https://aistudio.google.com/api-keys).
Do not commit the key to GitHub or put it in a source file.

## Replacing source files

Stop the running Streamlit process, then extract the corrected source ZIP into
the existing project root and allow source files to be replaced. Keep the
existing `.env`, `uploads/`, `research_papers/`, SQLite database, and ChromaDB
directory in place. The ZIP intentionally excludes those local files.
