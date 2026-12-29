import hmac
import json
import os
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

import streamlit as st


st.set_page_config(
    page_title="ResearchLens",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


from sentence_transformers import SentenceTransformer

from agentic_rag import run_agentic_rag
from database.db_manager import (
    add_document,
    get_all_documents,
    get_chunks,
    get_embedding_count,
    get_total_embedding_count,
    initialize_database,
    save_chunks,
)
from document_processing.chunking import create_chunks
from document_processing.pdf_extractor import (
    extract_pdf_metadata,
    extract_text_from_pdf,
)
from document_processing.storage import save_uploaded_pdf
from embeddings.embedding_manager import generate_embeddings_for_file
from llm_client import BASE_URL, GEMINI_API_KEY, LLM_PROVIDER, MODEL_NAME
from retrieval.reranker import load_reranker
from vector_store.chroma_manager import (
    count_embeddings_for_file,
    get_vector_count,
)


def require_demo_access():
    """Protect hosted demo access with a shared passcode from the environment."""
    access_required = os.getenv("RESEARCHLENS_REQUIRE_ACCESS", "false").lower() == "true"
    try:
        access_required = access_required or str(
            st.secrets.get("RESEARCHLENS_REQUIRE_ACCESS", "false")
        ).lower() == "true"
    except Exception:
        pass

    access_password = os.getenv("RESEARCHLENS_ACCESS_PASSWORD", "").strip()
    if not access_password:
        try:
            access_password = str(
                st.secrets.get("RESEARCHLENS_ACCESS_PASSWORD", "")
            ).strip()
        except Exception:
            pass
    if not access_password:
        if access_required:
            st.error("The demo access code has not been configured yet.")
            st.stop()
        return

    if st.session_state.get("researchlens_authenticated"):
        with st.sidebar:
            if st.button("Sign out", use_container_width=True):
                st.session_state.pop("researchlens_authenticated", None)
                st.rerun()
        return

    st.title("ResearchLens")
    st.subheader("Faculty demo access")
    st.caption("Enter the access code shared by the project team.")
    with st.form("researchlens_access_form"):
        entered_password = st.text_input("Access code", type="password")
        submitted = st.form_submit_button("Continue", type="primary")
    if submitted:
        if hmac.compare_digest(
            entered_password.encode("utf-8"), access_password.encode("utf-8")
        ):
            st.session_state.researchlens_authenticated = True
            st.rerun()
        st.error("That access code is not correct.")
    st.stop()


require_demo_access()


@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource
def get_reranker():
    return load_reranker()


def check_ai_status():
    """Check model configuration and, for Ollama, the model endpoint."""
    if LLM_PROVIDER == "gemini":
        return "Ready" if GEMINI_API_KEY else "Not configured"

    url = BASE_URL.rstrip("/") + "/api/tags"
    try:
        request = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(request, timeout=3) as response:
            payload = json.loads(response.read().decode("utf-8"))
        model_names = {
            item.get("name", "") for item in payload.get("models", [])
            if isinstance(item, dict)
        }
        model_ready = MODEL_NAME in model_names or any(
            name.split(":", 1)[0] == MODEL_NAME.split(":", 1)[0]
            for name in model_names
        )
        return "Ready" if model_ready else "Model missing"
    except (OSError, urllib.error.URLError, ValueError, TypeError):
        return "Offline"


def format_added_date(value):
    if not value:
        return "Date unavailable"
    try:
        return datetime.fromisoformat(str(value)).strftime("%b %d, %Y")
    except ValueError:
        return str(value)


def render_dashboard_hero():
    st.markdown("""
    <div style="background:#315F58;color:#F7FAF7;border-radius:20px;
                padding:28px 32px;margin:4px 0 22px 0;">
      <div style="font-size:12px;font-weight:700;letter-spacing:.16em;
                  text-transform:uppercase;color:#C5D9D1;">
        ResearchLens&nbsp; / &nbsp;Academic intelligence
      </div>
      <div style="font-size:30px;font-weight:650;line-height:1.2;
                  margin-top:12px;">
        Your research, connected.
      </div>
      <div style="font-size:16px;line-height:1.55;max-width:720px;
                  color:#E2ECE7;margin-top:8px;">
        Search across your papers, follow the evidence, and keep your
        research library organized in one calm workspace.
      </div>
    </div>
    """, unsafe_allow_html=True)


def render_paper_card(document):
    chunks = get_chunks(document["id"])
    chunk_count = len(chunks)
    embedding_count = get_embedding_count(document["id"])
    chroma_count = None
    try:
        chroma_count = count_embeddings_for_file(document["file_hash"])
        if chunk_count == 0:
            processing_status = "Not processed"
        elif embedding_count != chunk_count:
            processing_status = "Processing incomplete"
        elif chroma_count != embedding_count:
            processing_status = "Index needs synchronization"
        else:
            processing_status = "Ready for retrieval"
    except Exception:
        processing_status = "Vector index unavailable"

    paper_title = document["title"] or document["original_name"] or "Research paper"
    with st.container(border=True):
        st.subheader(paper_title)
        st.caption(document["author"] or "Author unavailable")
        st.caption(document["original_name"] or "Filename unavailable")

        if processing_status == "Ready for retrieval":
            st.markdown("🟢 **Ready for retrieval**")
        elif processing_status == "Not processed":
            st.markdown("⚪ **Not processed**")
        else:
            st.markdown(f"🟠 **{processing_status}**")

        st.caption(
            f"{chunk_count} chunks  |  {embedding_count} SQLite embeddings  |  "
            f"{chroma_count if chroma_count is not None else '—'} ChromaDB vectors"
        )
        st.caption(f"Added {format_added_date(document['created_at'])}")

        with st.expander("Paper details and passages"):
            st.write("**Subject:**", document["subject"] or "Not available")
            st.write("**Keywords:**", document["keywords"] or "Not available")
            if chunks:
                st.markdown("**Stored passages**")
                for chunk in chunks[:3]:
                    st.caption(f"Page {chunk['page_number']}")
                    st.write(chunk["text"])
            else:
                st.caption("No passages have been indexed yet.")

        file_path = document["file_path"]
        if file_path and os.path.exists(file_path):
            with open(file_path, "rb") as pdf_file:
                st.download_button(
                    "Download paper",
                    data=pdf_file.read(),
                    file_name=document["original_name"] or "research-paper.pdf",
                    mime="application/pdf",
                    key=f"download_{document['id']}",
                    use_container_width=True,
                )
        else:
            st.caption("Original PDF is unavailable at its stored path.")


def process_uploaded_paper(paper):
    """Run the existing PDF, SQLite, embedding, and ChromaDB workflow."""
    file_path = save_uploaded_pdf(paper)
    pages = extract_text_from_pdf(paper)
    if not pages:
        raise ValueError("No selectable text was found. Scanned PDFs need OCR.")

    metadata = extract_pdf_metadata(paper)
    file_hash = Path(file_path).stem
    inserted = add_document(
        file_hash=file_hash,
        original_name=paper.name,
        file_path=file_path,
        metadata=metadata,
    )
    chunks = create_chunks(pages)
    new_chunks = save_chunks(file_hash, chunks)

    with st.spinner("Generating and synchronizing embeddings..."):
        model = load_embedding_model()
        new_embeddings = generate_embeddings_for_file(file_hash, model)

    return {
        "file_path": file_path,
        "file_hash": file_hash,
        "pages": pages,
        "metadata": metadata,
        "chunks": chunks,
        "new_chunks": new_chunks,
        "new_embeddings": new_embeddings,
        "inserted": inserted,
    }


def render_upload_form(key="paper_upload_form"):
    """Render the shared upload workflow on Dashboard and My Papers."""
    with st.container(border=True):
        st.subheader("Add research papers")
        st.caption("Upload searchable PDFs to your private research library.")
        with st.form(key, clear_on_submit=True):
            uploaded_files = st.file_uploader(
                "Choose PDF files",
                type=["pdf"],
                accept_multiple_files=True,
                help="Text-based PDFs are supported. Scanned PDFs require OCR.",
            )
            submitted = st.form_submit_button(
                "Process selected papers", type="primary", use_container_width=True
            )

        if not submitted:
            return
        if not uploaded_files:
            st.warning("Choose at least one PDF before submitting.")
            return

        for paper in uploaded_files:
            with st.status(f"Processing {paper.name}…", expanded=False) as status:
                try:
                    result = process_uploaded_paper(paper)
                except Exception as error:
                    status.update(label=f"Could not process {paper.name}", state="error")
                    st.error(str(error))
                    continue

                if result["inserted"]:
                    status.update(label=f"Indexed {paper.name}", state="complete")
                else:
                    status.update(
                        label=f"Checked existing paper: {paper.name}", state="complete"
                    )

            st.caption(
                f"{len(result['pages'])} text pages · {len(result['chunks'])} chunks · "
                f"{result['new_embeddings']} new embeddings · "
                f"{paper.size / 1024:.0f} KB"
            )
            metadata = result["metadata"]
            with st.expander(f"Review {paper.name}"):
                detail_col, text_col = st.columns([1, 2])
                with detail_col:
                    st.write("**Title**", metadata.get("title") or paper.name)
                    st.write("**Author**", metadata.get("author") or "Not available")
                    st.write("**Subject**", metadata.get("subject") or "Not available")
                with text_col:
                    st.write("**Extracted text preview**")
                    st.write(result["pages"][0]["text"][:1600])


def render_assistant_message(message):
    response = message.get("response")
    if not response:
        st.markdown(message.get("content", ""))
        return

    citation_check = response.get("citation_validation", {})
    faithfulness = response.get("faithfulness_evaluation", {})
    evaluation = response.get("evaluation", {})
    sources = response.get("sources", [])

    answer_col, evidence_col = st.columns([1.65, 1], gap="large")
    with answer_col:
        st.markdown("#### ResearchLens answer")
        if not evaluation.get("sufficient", False) and sources:
            st.warning("The retrieved evidence may not fully answer this question.")
        st.markdown(message.get("content", ""))
        if response.get("query_type"):
            st.caption(
                f"{response['query_type'].replace('_', ' ').title()}  |  "
                f"{response.get('retrieval_rounds', 1)} retrieval round(s)"
            )

    with evidence_col:
        st.markdown("#### Evidence")
        if not sources:
            st.info("No supporting passages were retrieved.")
        else:
            citation_state = "IDs checked" if citation_check.get("valid") else "Review citations"
            st.caption(f"{len(sources)} passages  |  {citation_state}")
            for source in sources:
                source_id = source.get("source_id", "?")
                title = source.get("title") or source.get("filename") or "Research paper"
                short_title = title if len(title) <= 32 else title[:29] + "…"
                with st.popover(f"{source_id}  ·  {short_title}"):
                    st.markdown(f"**{title}**")
                    st.caption(
                        f"{source.get('filename') or 'Filename unavailable'}  |  "
                        f"Page {source.get('page_number') or 'unknown'}"
                    )
                    st.write(source.get("text", ""))

        status = faithfulness.get("status", "not evaluated")
        if citation_check.get("valid"):
            st.caption("✓ Citation IDs match the source list")
        elif sources:
            st.caption("! Review citation references")
        if status == "passed":
            st.caption("✓ Faithfulness review passed")
        elif status == "failed":
            st.caption("! Faithfulness review found unsupported claims")

        with st.expander("Verification details"):
            st.write("Evidence sufficient:", evaluation.get("sufficient", False))
            if evaluation.get("reason"):
                st.write("Evidence review:", evaluation["reason"])
            if faithfulness.get("reason"):
                st.write("Faithfulness review:", faithfulness["reason"])
            for claim in faithfulness.get("unsupported_claims", []):
                st.warning(f"Claim to review: {claim}")


def render_recent_exchange(history):
    if not history:
        return

    answer_index = next(
        (index for index in range(len(history) - 1, -1, -1)
         if history[index].get("role") == "assistant"),
        None,
    )
    if answer_index is None:
        return

    question_index = next(
        (index for index in range(answer_index - 1, -1, -1)
         if history[index].get("role") == "user"),
        None,
    )
    earlier = history[:question_index] if question_index is not None else history[:answer_index]
    if earlier:
        with st.expander(f"Earlier conversation  ·  {len(earlier) // 2} previous turn(s)"):
            for item in earlier:
                if item.get("role") == "user":
                    st.markdown("**You**")
                    st.write(item.get("content", ""))
                elif item.get("role") == "assistant":
                    st.markdown("**ResearchLens**")
                    st.write(item.get("content", ""))
                st.divider()

    if question_index is not None:
        with st.chat_message("user"):
            st.markdown(history[question_index].get("content", ""))
    with st.chat_message("assistant"):
        render_assistant_message(history[answer_index])


initialize_database()

with st.sidebar:
    st.markdown("""
    <div style="display:flex;align-items:center;gap:12px;padding:10px 2px 14px;">
      <div style="background:#315F58;color:#FFFFFF;border-radius:12px;
                  width:38px;height:38px;display:flex;align-items:center;
                  justify-content:center;font-size:16px;font-weight:700;">
        RL
      </div>
      <div>
        <div style="font-size:17px;font-weight:700;line-height:1.2;">
          ResearchLens
        </div>
        <div style="font-size:11px;color:#5D706A;letter-spacing:.06em;">
          RESEARCH WORKSPACE
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()
    navigation_label = st.radio(
        "Workspace",
        ["Overview", "Paper library", "Research assistant"],
        format_func=lambda value: {
            "Overview": "⌂  Overview",
            "Paper library": "▤  Paper library",
            "Research assistant": "✳  Research assistant",
        }[value],
        label_visibility="collapsed",
    )
    page = {
        "Overview": "Dashboard",
        "Paper library": "My Papers",
        "Research assistant": "Ask ResearchLens",
    }[navigation_label]
    st.divider()
    with st.container(border=True):
        st.caption("AI STATUS")
        ai_status = check_ai_status()
        if ai_status == "Ready":
            st.success(f"{('Gemini' if LLM_PROVIDER == 'gemini' else 'Ollama')} ready")
        elif ai_status == "Model missing":
            st.warning("Configured model not found")
        elif ai_status == "Not configured":
            st.error("Gemini API key not configured")
        else:
            st.error("Ollama unavailable")
        st.caption(f"Model  |  {MODEL_NAME}")


page_headers = {
    "Dashboard": (
        "Overview",
        "A clear view of your research library and indexing status.",
    ),
    "My Papers": (
        "My research library",
        "Search, review, and manage the papers in your workspace.",
    ),
    "Ask ResearchLens": (
        "Research assistant",
        "Ask questions grounded in your papers and inspect the evidence.",
    ),
}
title, description = page_headers[page]
if page == "Dashboard":
    render_dashboard_hero()
else:
    st.caption(f"RESEARCHLENS  /  {title.upper()}")
    st.title(title)
    st.caption(description)


if page == "Dashboard":
    documents = get_all_documents()
    total_papers = len(documents)
    total_chunks = sum(len(get_chunks(document["id"])) for document in documents)
    embedding_count = get_total_embedding_count()
    try:
        vector_count = get_vector_count()
        index_status = "Synced" if vector_count == embedding_count else "Needs review"
    except Exception:
        vector_count = None
        index_status = "Unavailable"

    st.markdown("### Library at a glance")
    metric_cols = st.columns(4)
    metric_cols[0].metric("Papers", total_papers)
    metric_cols[1].metric("Text chunks", total_chunks)
    metric_cols[2].metric("SQLite embeddings", embedding_count)
    metric_cols[3].metric(
        "ChromaDB vectors", vector_count if vector_count is not None else "Unavailable"
    )
    if index_status == "Synced":
        st.caption("Index status  |  Synced with SQLite")
    else:
        st.warning(f"Vector index status: {index_status}")

    recent_col, upload_col = st.columns([1.15, 0.85], gap="large")
    with recent_col:
        st.markdown("### Recent papers")
        if not documents:
            st.info("Your library is empty. Upload a paper to begin.")
        else:
            for document in documents[:5]:
                with st.container(border=True):
                    st.markdown(
                        f"**{document['title'] or document['original_name'] or 'Research paper'}**"
                    )
                    st.caption(
                        f"{document['author'] or 'Author unavailable'} · "
                        f"{document['original_name'] or 'Filename unavailable'}"
                    )
                    st.caption(f"Added {format_added_date(document['created_at'])}")

    with upload_col:
        render_upload_form("dashboard_upload_form")

elif page == "My Papers":
    documents = get_all_documents()
    if documents:
        search_col, author_col = st.columns([1.5, 1])
        with search_col:
            search_query = st.text_input(
                "Search your library", placeholder="Search by title or filename"
            ).strip().casefold()
        with author_col:
            authors = sorted({d["author"] for d in documents if d["author"]})
            selected_author = st.selectbox("Author", ["All authors", *authors])

        filtered_documents = []
        for document in documents:
            title_text = (document["title"] or "").casefold()
            filename = (document["original_name"] or "").casefold()
            author = document["author"] or ""
            if search_query and search_query not in title_text and search_query not in filename:
                continue
            if selected_author != "All authors" and author != selected_author:
                continue
            filtered_documents.append(document)

        st.caption(f"{len(filtered_documents)} papers")
        if not filtered_documents:
            st.info("No papers match these filters.")
        paper_columns = st.columns(2, gap="large")
        for index, document in enumerate(filtered_documents):
            with paper_columns[index % 2]:
                render_paper_card(document)
    else:
        st.info("Your library is empty. Add a text-based PDF to get started.")

    with st.expander("Add papers to your library", expanded=not documents):
        render_upload_form("library_upload_form")

elif page == "Ask ResearchLens":
    st.write(
        "ResearchLens searches your library, checks whether the evidence is "
        "sufficient, and shows the passages behind its response."
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    action_col, _ = st.columns([1, 5])
    with action_col:
        if st.button("Clear conversation", disabled=not st.session_state.chat_history):
            st.session_state.chat_history = []
            st.rerun()

    if st.session_state.chat_history:
        render_recent_exchange(st.session_state.chat_history)
    else:
        st.markdown("### Start with a research question")
        st.caption("Try one of these, or write your own below.")
        example_questions = [
            "What are the main findings across my papers?",
            "Which methods do the papers use?",
            "Where do the papers disagree?",
        ]
        example_cols = st.columns(3)
        for index, example in enumerate(example_questions):
            if example_cols[index].button(
                example, key=f"suggested_question_{index}", use_container_width=True
            ):
                st.session_state.pending_question = example

    question = st.chat_input("Ask a question about your research papers")
    pending_question = st.session_state.pop("pending_question", None)
    question = question or pending_question
    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching your papers and checking the evidence..."):
                    model = load_embedding_model()
                    reranker = get_reranker()
                    response = run_agentic_rag(question, model, reranker)
                assistant_message = {
                    "role": "assistant",
                    "content": response.get("answer", "No answer was generated."),
                    "response": response,
                }
                render_assistant_message(assistant_message)
                st.session_state.chat_history.append(assistant_message)
            except Exception as error:
                failure = {
                    "role": "assistant",
                    "content": f"ResearchLens encountered an error: {error}",
                }
                st.error(failure["content"])
                st.session_state.chat_history.append(failure)
