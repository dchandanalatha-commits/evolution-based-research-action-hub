import importlib.util
import time
from pathlib import Path

import streamlit as st

from graph import graph
from tools import close_vector_connections, reinitialize_vector_tool

PHASE1_DIR = Path(__file__).resolve().parent.parent / "phase1"
DATA_DIR = PHASE1_DIR / "data"
DB_DIR = PHASE1_DIR / "vectordb"

_ingest_spec = importlib.util.spec_from_file_location("ingest", PHASE1_DIR / "ingest.py")
_ingest_module = importlib.util.module_from_spec(_ingest_spec)
_ingest_spec.loader.exec_module(_ingest_module)
run_ingestion = _ingest_module.run_ingestion

st.set_page_config(
    page_title="Evolution-Based Research & Action Hub",
    page_icon="🧠",
    layout="wide",
)

if "messages" not in st.session_state:
    st.session_state.messages = []

if "last_report" not in st.session_state:
    st.session_state.last_report = None

if "last_research_data" not in st.session_state:
    st.session_state.last_research_data = None

if "last_web_data" not in st.session_state:
    st.session_state.last_web_data = None

if "last_analysis" not in st.session_state:
    st.session_state.last_analysis = None


def build_graph_input(topic: str) -> dict:
    """Build graph input with persisted research context from the session."""
    graph_input = {"topic": topic.strip()}

    if st.session_state.get("last_report"):
        graph_input["report"] = st.session_state.last_report

    if st.session_state.get("last_research_data"):
        graph_input["research_data"] = st.session_state.last_research_data

    if st.session_state.get("last_web_data"):
        graph_input["web_data"] = st.session_state.last_web_data

    if st.session_state.get("last_analysis"):
        graph_input["analysis"] = st.session_state.last_analysis

    return graph_input


def update_session_context(result: dict) -> None:
    """Persist research outputs so later routes can reuse them."""
    if result.get("report"):
        st.session_state.last_report = result["report"]

    if result.get("research_data"):
        st.session_state.last_research_data = result["research_data"]

    if result.get("web_data"):
        st.session_state.last_web_data = result["web_data"]

    if result.get("analysis"):
        st.session_state.last_analysis = result["analysis"]


def is_file_lock_error(exc: Exception) -> bool:
    """Detect Windows file-lock errors such as WinError 32."""
    if isinstance(exc, PermissionError):
        return True

    if isinstance(exc, OSError):
        winerror = getattr(exc, "winerror", None)
        if winerror == 32:
            return True
        message = str(exc).lower()
        if "being used by another process" in message:
            return True
        if "chroma.sqlite3" in message:
            return True

    return False


def format_ingestion_error(exc: Exception) -> str:
    """Return a user-friendly ingestion error message."""
    if is_file_lock_error(exc):
        return (
            "The vector database is temporarily locked by another process. "
            "Connections were closed automatically. Please click "
            "**Process Documents** again in a few seconds."
        )
    return f"Document processing failed: {exc}"


def process_documents_safely(data_path: str, db_path: str, max_retries: int = 5) -> dict:
    """
    Close Chroma connections, rebuild the vector database, and reinitialize tools.
    Retries gracefully when Windows file locking occurs.
    """
    last_error = None

    for attempt in range(max_retries):
        close_vector_connections()
        try:
            result = run_ingestion(data_path=data_path, db_path=db_path)
            reinitialize_vector_tool()
            return result
        except Exception as exc:
            last_error = exc
            if is_file_lock_error(exc) and attempt < max_retries - 1:
                close_vector_connections()
                time.sleep(1.5 * (attempt + 1))
                continue
            close_vector_connections()
            raise last_error from exc

    if last_error is not None:
        raise last_error

    raise RuntimeError("Document processing failed for an unknown reason.")

def format_documents_response(result: dict) -> str:
    """Format internal document research output with answer text and sources."""
    sections = ["**Route:** Internal Documents"]

    source_document = result.get("source_document", "").strip()
    if source_document and "**Source Document:**" not in result.get("research_data", ""):
        sections.append(f"**Source Document:**\n{source_document}")

    research_data = result.get("research_data", "").strip()
    if research_data:
        sections.append(research_data)
    else:
        sections.append("_No research data was returned._")

    sources = result.get("sources") or []
    if sources:
        source_lines = "\n".join(f"- {source}" for source in sources)
        sections.append(f"**Sources:**\n{source_lines}")

    status = result.get("status")
    if status:
        sections.append(f"_Status: `{status}`_")

    return "\n\n".join(sections)


def format_web_response(result: dict) -> str:
    """Format Tavily web search output with answer text and sources."""
    sections = ["**Route:** Web Search"]

    web_data = result.get("web_data", "").strip()
    if web_data:
        sections.append(web_data)
    else:
        sections.append("_No web data was returned._")

    sources = result.get("sources") or []
    if sources:
        source_lines = "\n".join(f"- {source}" for source in sources)
        sections.append(f"**Sources:**\n{source_lines}")

    status = result.get("status")
    if status:
        sections.append(f"_Status: `{status}`_")

    return "\n\n".join(sections)

def build_assistant_message(result: dict) -> dict:
    """Convert a LangGraph result into a chat message dictionary."""
    if result.get("error") or result.get("status") == "error":
        return {
            "role": "assistant",
            "content": f"**Error:** {result.get('error', 'An unknown error occurred.')}",
            "intent": result.get("intent", "error"),
        }

    intent = result.get("intent", "chat")

    if intent == "chat":
        content = result.get("chat_response") or result.get("response", "")
        if not content:
            content = "_No response generated._"
        return {
            "role": "assistant",
            "content": content,
            "intent": intent,
        }

    if intent == "documents":
        return {
            "role": "assistant",
            "content": format_documents_response(result),
            "intent": intent,
        }

    if intent == "web":
        return {
            "role": "assistant",
            "content": format_web_response(result),
            "intent": intent,
        }

    if intent == "report":
        report = result.get("report", "").strip()
        if report:
            content = report
        else:
            content = "_No report generated._"
        return {
            "role": "assistant",
            "content": content,
            "intent": intent,
            "report": report,
            "report_type": result.get("report_type", "academic"),
            "download_content": report or content,
        }

    if intent == "email":
        email = result.get("email", {})
        if isinstance(email, dict):
            subject = email.get("subject", "").strip()
            body = email.get("body", "").strip()
            if not subject:
                subject = "_No subject generated._"
            if not body:
                body = "_No body generated._"
            content = f"**Subject:** {subject}\n\n**Body:**\n\n{body}"
            email_data = {
                "subject": email.get("subject", "").strip(),
                "body": email.get("body", "").strip(),
            }
        else:
            subject = ""
            body = str(email)
            content = f"**Body:**\n\n{body}"
            email_data = {"subject": subject, "body": body}
        return {
            "role": "assistant",
            "content": content,
            "intent": intent,
            "email": email_data,
        }

    content = result.get("response", "")
    if not content:
        content = result.get("chat_response", "")
    if not content:
        content = result.get("research_data", "")
    if not content:
        content = "_No response generated._"

    return {
        "role": "assistant",
        "content": content,
        "intent": intent,
        "download_content": content,
    }

def render_assistant_extras(message: dict, key_suffix: str) -> None:
    """Render download actions for assistant messages."""
    if message.get("role") != "assistant":
        return

    content = message.get("content", "").strip()
    if not content:
        return

    intent = message.get("intent", "response")
    if intent == "report":
        file_name = "report.md"
    elif intent == "email":
        file_name = "email.md"
    elif intent == "documents":
        file_name = "document_research.md"
    elif intent == "web":
        file_name = "web_research.md"
    else:
        file_name = "response.md"

    st.download_button(
        label="Download Response",
        data=content,
        file_name=file_name,
        mime="text/markdown",
        key=f"download_response_{key_suffix}",
    )

def render_message(message: dict, index: int) -> None:
    """Render a single chat message with route-specific extras."""
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            render_assistant_extras(message, str(index))

st.title("Evolution-Based Research & Action Hub")
st.caption(
    "Chat with your AI Research Assistant — documents, web search, reports, and email drafts."
)

with st.sidebar:
    st.header("Document Upload")
    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button("Process Documents", use_container_width=True):
        saved_count = 0
        if uploaded_files:
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            for uploaded_file in uploaded_files:
                file_path = DATA_DIR / uploaded_file.name
                with open(file_path, "wb") as output_file:
                    output_file.write(uploaded_file.getbuffer())
                saved_count += 1

        with st.spinner("Closing database connections and rebuilding vector store..."):
            try:
                result = process_documents_safely(
                    data_path=str(DATA_DIR),
                    db_path=str(DB_DIR),
                )
                pdf_count = result.get("pdf_count", 0)
                page_count = result.get("page_count", 0)
                chunk_count = result.get("chunk_count", 0)

                if pdf_count == 0:
                    st.warning("No PDF files found in the data folder. Upload PDFs first.")
                else:
                    st.success(f"Successfully processed {pdf_count} PDF(s).")
                    st.info(
                        f"Pages indexed: {page_count} | "
                        f"Chunks created: {chunk_count}"
                    )
                    if saved_count > 0:
                        st.caption(f"Saved {saved_count} newly uploaded file(s) to data/.")
                    st.caption("Vector database reloaded. You can continue chatting immediately.")
            except Exception as exc:
                st.error(format_ingestion_error(exc))

    st.divider()
    st.header("About")
    st.markdown(
        """
The assistant routes your message automatically:

- **Chat** — general questions and conversation
- **Documents** — search uploaded PDFs and internal research
- **Web** — latest news and current information
- **Report** — long-form research reports (Academic by default; request Executive Business Report or Research Brief)
- **Email** — draft a professional email
        """
    )
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.last_report = None
        st.session_state.last_research_data = None
        st.session_state.last_web_data = None
        st.session_state.last_analysis = None
        st.rerun()

for index, message in enumerate(st.session_state.messages):
    render_message(message, index)

if prompt := st.chat_input("Ask a question, search documents, or request a report..."):
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        spinner_label = (
            "Generating long-form report (several minutes — one section at a time)..."
            if "report" in prompt.lower()
            else "Thinking..."
        )
        with st.spinner(spinner_label):
            try:
                result = graph.invoke(build_graph_input(prompt))
                update_session_context(result)
                assistant_message = build_assistant_message(result)
            except Exception as exc:
                assistant_message = {
                    "role": "assistant",
                    "content": f"**Error:** {exc}",
                    "intent": "error",
                }

        st.markdown(assistant_message["content"])
        render_assistant_extras(
            assistant_message,
            f"live_{len(st.session_state.messages)}",
        )

    st.session_state.messages.append(assistant_message)