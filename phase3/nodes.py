import logging
import os
import re

import requests
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

from report_templates import (
    DOCUMENT_TYPE_LABELS,
    build_references_section,
    build_report_metadata,
    build_title_page,
    detect_document_type,
    section_specs_for_document_type,
    strip_references_section,
    tone_for_document_type,
    utc_date_string,
    word_targets,
)
from state import ActorState
from tools import chroma_manager, create_tavily_web_search_tool

load_dotenv()

web_tool = create_tavily_web_search_tool()

CHAT_KEYWORDS = ("hi", "hello", "hey", "thanks", "how are you")
DOCUMENT_KEYWORDS = (
    "pdf",
    "paper",
    "document",
    "uploaded",
    "research paper",
    "internal document",
    "resume",
    "my documents",
    "my pdfs",
    "uploaded document",
    "uploaded pdf",
    "uploaded papers",
    "compare documents",
    "compare pdfs",
    "compare uploaded",
    "difference between",
    "tell me about the document",
    "information about the",
)
WEB_KEYWORDS = ("latest", "recent", "current", "today", "news", "trend", "2026")
REPORT_KEYWORDS = (
    "report",
    "summary report",
    "generate report",
    "research report",
    "academic report",
    "full report",
    "detailed report",
    "write a report",
    "long-form report",
    "long form report",
)
EMAIL_KEYWORDS = ("email", "draft email", "send email")

REPORT_PHRASES = (
    "generate a report",
    "write a report",
    "create a report",
    "research report",
    "academic research report",
    "academic report",
    "executive business report",
    "business report",
    "research brief",
    "brief report",
    "summary brief",
)

INTENT_PRIORITY = (
    ("email", EMAIL_KEYWORDS),
    ("report", REPORT_KEYWORDS),
    ("documents", DOCUMENT_KEYWORDS),
    ("web", WEB_KEYWORDS),
    ("chat", CHAT_KEYWORDS),
)


def _matches_keyword(text: str, keyword: str) -> bool:
    if " " in keyword:
        return keyword in text
    return bool(re.search(rf"\b{re.escape(keyword)}\b", text))


def _is_report_query(query: str) -> bool:
    """Detect report-generation requests (must win over .pdf document routing)."""
    if any(phrase in query for phrase in REPORT_PHRASES):
        return True
    return any(_matches_keyword(query, keyword) for keyword in REPORT_KEYWORDS)


def classify_intent(topic: str) -> str:
    """Classify user input into a routing intent."""
    query = topic.lower().strip()

    if _is_report_query(query):
        return "report"

    if re.search(r"\.pdf\b", query, re.IGNORECASE):
        return "documents"
    if chroma_manager.is_comparison_query(topic) and any(
        phrase in query
        for phrase in (
            "compare documents",
            "compare pdfs",
            "compare uploaded",
            "difference between",
        )
    ):
        return "documents"

    for intent, keywords in INTENT_PRIORITY:
        if any(_matches_keyword(query, keyword) for keyword in keywords):
            return intent

    return "chat"


def router_node(state: ActorState) -> dict:
    """
    Classify the user's topic and set the routing intent.

    Reads state["topic"] and returns intent + status for conditional graph routing.
    """
    try:
        topic = state.get("topic", "").strip()
        if not topic:
            return {
                "status": "error",
                "error": "No topic provided to router_node.",
            }

        intent = classify_intent(topic)
        return {
            "intent": intent,
            "status": "routed",
        }
    except Exception as e:
        return {
            "status": "error",
            "error": f"Router node error: {e}",
        }


OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
CHAT_MODEL = os.getenv("OPENROUTER_CHAT_MODEL", "openai/gpt-3.5-turbo")
REPORT_MODEL = os.getenv("OPENROUTER_REPORT_MODEL") or CHAT_MODEL
_last_openrouter_model: str = CHAT_MODEL

REPORT_TYPE_LABELS = {
    "academic": "Academic Research Report",
    "executive": "Executive Business Report",
    "brief": "Research Brief",
}


def _is_model_unavailable_error(exc: Exception) -> bool:
    """Return True when OpenRouter rejects the requested model (e.g. 404)."""
    if isinstance(exc, requests.HTTPError):
        response = exc.response
        if response is not None and response.status_code == 404:
            return True
    message = str(exc).lower()
    return "404" in message and ("not found" in message or "no endpoints" in message)


def call_openrouter(
    prompt: str,
    model: str | None = None,
    max_tokens: int | None = None,
    timeout: int = 45,
    fallback_model: str | None = None,
) -> str:
    """
    Call the OpenRouter API with the provided prompt and return the response.

    If the requested model is unavailable (404), retries once with fallback_model.
    """
    global _last_openrouter_model

    if not OPENROUTER_API_KEY:
        raise ValueError("OPENROUTER_API_KEY not set in environment variables.")

    model = model or CHAT_MODEL
    logger.info("OpenRouter request: model=%s max_tokens=%s", model, max_tokens)

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }
    data: dict = {
        "model": model,
        "messages": [
            {"role": "user", "content": prompt}
        ],
    }
    if max_tokens is not None:
        data["max_tokens"] = max_tokens
    try:
        response = requests.post(
            OPENROUTER_API_URL,
            headers=headers,
            json=data,
            timeout=timeout,
        )
        response.raise_for_status()
        result = response.json()
        _last_openrouter_model = model
        return result["choices"][0]["message"]["content"].strip()
    except requests.HTTPError as exc:
        if (
            fallback_model
            and fallback_model != model
            and _is_model_unavailable_error(exc)
        ):
            logger.warning(
                "OpenRouter model '%s' unavailable; falling back to '%s'",
                model,
                fallback_model,
            )
            return call_openrouter(
                prompt,
                model=fallback_model,
                max_tokens=max_tokens,
                timeout=timeout,
                fallback_model=None,
            )
        detail = ""
        if exc.response is not None:
            detail = exc.response.text[:300]
        raise RuntimeError(
            f"OpenRouter API error: {exc} | model={model} | {detail}"
        ) from exc
    except Exception as exc:
        raise RuntimeError(f"OpenRouter API error: {exc} | model={model}") from exc


def call_openrouter_for_report(
    prompt: str,
    max_tokens: int | None = None,
    timeout: int = 180,
) -> str:
    """Call OpenRouter for report generation with chat-model fallback."""
    return call_openrouter(
        prompt,
        model=REPORT_MODEL,
        max_tokens=max_tokens,
        timeout=timeout,
        fallback_model=CHAT_MODEL,
    )


CHAT_SYSTEM_PROMPT = """You are the Evolution-Based Research & Action Hub.

You are an intelligent AI Research Assistant with access to:
* Uploaded PDF documents (hybrid search + reranking)
* Live web search for current information
* Executive report generation
* Professional email drafting

Know when to guide users:
* Document questions -> suggest asking about uploaded PDFs directly
* Current events/news -> suggest asking for latest/web search
* Formal deliverables -> suggest requesting a report or email draft

Answer clearly in the format the user requests.
Be conversational, accurate, and helpful."""


def chat_node(state: ActorState) -> dict:
    """
    Handle general conversation and explanatory questions via OpenRouter.
    """
    try:
        topic = state.get("topic", "").strip()
        if not topic:
            return {
                "status": "error",
                "error": "No topic provided to chat_node.",
            }

        prompt = f"{CHAT_SYSTEM_PROMPT}\n\nUser: {topic}"
        response = call_openrouter(prompt)
        return {
            "chat_response": response,
            "response": response,
            "status": "chat_complete",
        }
    except Exception as e:
        return {
            "status": "error",
            "error": f"Chat node error: {e}",
        }


def _format_tavily_results(results) -> str:
    """Convert Tavily tool output into readable text."""
    if isinstance(results, str):
        return results.strip()

    if isinstance(results, list):
        sections = []
        for index, item in enumerate(results, start=1):
            if isinstance(item, dict):
                title = item.get("title", "Untitled")
                url = item.get("url", "")
                content = item.get("content", "")
                section = f"### {index}. {title}"
                if url:
                    section += f"\n**URL:** {url}"
                if content:
                    section += f"\n\n{content}"
                sections.append(section)
            else:
                sections.append(str(item))
        return "\n\n".join(sections).strip()

    return str(results).strip()


def web_search_node(state: ActorState) -> dict:
    """
    Search the live web with Tavily and summarize results via OpenRouter.
    """
    try:
        topic = state.get("topic", "").strip()
        if not topic:
            return {
                "status": "error",
                "error": "No topic provided to web_search_node.",
            }

        raw_results = web_tool.run(topic)
        formatted_results = _format_tavily_results(raw_results)

        summary_prompt = (
            "Summarize the following search results.\n\n"
            "Provide:\n\n"
            "* Key Findings\n"
            "* Important Updates\n"
            "* Short Summary\n\n"
            "Keep it concise and readable.\n\n"
            f"Search Results:\n{formatted_results}"
        )
        summarized_response = call_openrouter(summary_prompt)

        return {
            "web_data": summarized_response,
            "sources": ["tavily"],
            "status": "web_complete",
        }
    except Exception as e:
        return {
            "status": "error",
            "error": f"Web search node error: {e}",
        }


DOCUMENT_WIDE_PHRASES = (
    "summarize my uploaded papers",
    "summarize all documents",
    "summarize uploaded pdfs",
    "summarize uploaded pdf",
    "summarize all pdfs",
    "summarize all papers",
    "what themes exist across documents",
    "themes across documents",
    "themes across all documents",
    "across all documents",
    "across all papers",
    "all uploaded papers",
    "all uploaded documents",
    "all uploaded pdfs",
    "summarize my documents",
    "summarize my pdfs",
    "compare uploaded documents",
    "compare all documents",
    "compare my documents",
    "compare my pdfs",
)


def _is_document_wide_summary_query(topic: str) -> bool:
    """Detect requests to summarize across all uploaded documents."""
    query = topic.lower().strip()

    if any(phrase in query for phrase in DOCUMENT_WIDE_PHRASES):
        return True

    has_summarize = "summarize" in query
    has_all_scope = any(word in query for word in ("all", "uploaded", "every", "entire"))
    has_document_ref = any(
        word in query for word in ("document", "documents", "paper", "papers", "pdf", "pdfs")
    )

    if has_summarize and has_all_scope and has_document_ref:
        return True

    if "themes" in query and ("across" in query or "all" in query) and has_document_ref:
        return True

    return False


def _format_sources_referenced(document_names: list[str]) -> str:
    """Format a Sources Referenced section for multi-document summaries."""
    if not document_names:
        return ""

    source_lines = "\n".join(f"- {name}" for name in document_names)
    return f"\n\n**Sources Referenced:**\n{source_lines}"


def _detect_format_instructions(topic: str) -> str:
    """Infer the user's requested output format from their query."""
    query = topic.lower().strip()

    if "compare" in query and any(
        word in query for word in ("table", "tabular", "tabular format")
    ):
        return (
            "Format your answer as:\n"
            "- A Markdown comparison table\n"
            "- A brief section on Similarities\n"
            "- A brief section on Differences\n"
            "Ground every point in the retrieved excerpts."
        )

    if any(
        phrase in query
        for phrase in ("tabular format", "in a table", "as a table", "table format")
    ):
        return (
            "Return the answer as a Markdown table grounded in the retrieved excerpts."
        )

    if re.search(r"\bone word\b", query):
        return "Respond with exactly one word based on the retrieved excerpts."

    if "one sentence" in query:
        return "Respond with exactly one sentence based on the retrieved excerpts."

    if "one paragraph" in query:
        return "Respond with exactly one paragraph based on the retrieved excerpts."

    bullet_match = re.search(r"(\d+)\s+bullet\s+point", query)
    if bullet_match:
        count = bullet_match.group(1)
        return (
            f"Return exactly {count} bullet points. "
            "Use only bullet points with no extra sections."
        )

    if "bullet point" in query:
        return (
            "Return only bullet points. "
            "Do not add report sections or headings beyond what is needed."
        )

    if any(word in query for word in ("mcq", "mcqs", "multiple choice")):
        return (
            "Generate multiple-choice questions in MCQ format.\n"
            "For each question include the question, options (A, B, C, D), "
            "and the correct answer.\n"
            "Base all questions on the retrieved excerpts."
        )

    if "quiz" in query:
        return (
            "Generate quiz questions based on the retrieved excerpts.\n"
            "Include questions and answers."
        )

    if "interview question" in query:
        return (
            "Generate interview questions with brief model answers "
            "based on the retrieved excerpts."
        )

    if any(
        word in query
        for word in ("ppt", "powerpoint", "presentation slide", "slide deck", "slides")
    ):
        return (
            "Create a slide-by-slide presentation outline.\n"
            "Use a clear structure such as:\n"
            "Slide 1: Title\n"
            "Slide 2: ...\n"
            "Base content on the retrieved excerpts."
        )

    if "literature review" in query:
        return (
            "Write a literature review based on the retrieved excerpts.\n"
            "Include thematic synthesis, key contributions, and connections "
            "across sources."
        )

    if "research gap" in query:
        return (
            "Focus on identifying and explaining research gaps evident in "
            "the retrieved excerpts.\n"
            "Be specific and evidence-based."
        )

    if "executive summary" in query and "report" not in query:
        return (
            "Provide an executive summary only, based on the retrieved excerpts."
        )

    if any(
        phrase in query
        for phrase in (
            "detailed report",
            "full report",
            "research report",
            "generate a report",
            "write a report",
        )
    ):
        return (
            "Generate a professional research report with:\n"
            "1. Executive Summary\n"
            "2. Background & Context\n"
            "3. Key Findings\n"
            "4. Evidence & Supporting Insights\n"
            "5. Challenges / Risks\n"
            "6. Opportunities\n"
            "7. Strategic Recommendations\n"
            "8. Conclusion\n"
            "Use Markdown formatting."
        )

    if "email" in query and any(
        word in query for word in ("draft", "write", "create", "generate")
    ):
        return (
            "Draft a professional email based on the retrieved excerpts.\n"
            "Include Subject and Body."
        )

    if (
        "compare" in query
        or "comparison" in query
        or " versus " in query
        or re.search(r"\bvs\.?\b", query)
    ):
        table_note = ""
        if any(word in query for word in ("table", "tabular", "tabular format")):
            table_note = (
                "Include a Markdown comparison table with columns for each document.\n"
            )
        return (
            "Compare the referenced documents using only the retrieved excerpts.\n"
            "Provide these sections:\n"
            "* Similarities\n"
            "* Differences\n"
            "* Comparative Analysis\n"
            f"{table_note}"
            "Ground every point in the provided document excerpts."
        )

    return (
        "Answer the user's question directly using the retrieved document excerpts.\n"
        "Use the format implied by the question.\n"
        "Do not impose a generic executive-report structure unless the user asked for one."
    )


def _build_research_analysis_prompt(
    topic: str,
    retrieved_chunks: str,
    document_wide: bool = False,
    comparison_mode: bool = False,
) -> str:
    """Build a dynamic analysis prompt based on the user's requested format."""
    format_instructions = _detect_format_instructions(topic)

    context_note = ""
    if comparison_mode:
        context_note = (
            "The excerpts below are grouped by document. "
            "Each document was retrieved independently. "
            "Compare only the referenced documents.\n\n"
        )
    elif document_wide:
        context_note = (
            "The excerpts below come from ALL uploaded documents. "
            "Synthesize across sources where relevant.\n\n"
        )

    return (
        "You are an AI Research Assistant.\n\n"
        "Use ONLY the retrieved document excerpts below as your source of truth.\n"
        "Do not invent facts not supported by the excerpts.\n"
        "If the excerpts are insufficient, say so clearly.\n\n"
        f"{context_note}"
        f"User Question:\n{topic}\n\n"
        f"Output Format Instructions:\n{format_instructions}\n\n"
        "Follow the user's requested format exactly.\n"
        "If the user requests a table, return a table.\n"
        "If the user requests bullet points, return bullet points.\n"
        "If the user requests a paragraph, return a paragraph.\n"
        "Do not convert answers into an executive report unless explicitly requested.\n\n"
        f"Retrieved Document Excerpts:\n{retrieved_chunks}"
    )


def research_node(state: ActorState) -> dict:
    """
    Retrieve relevant document chunks from ChromaDB and summarize via OpenRouter.
    Supports document-wide summarization across all indexed PDFs when requested.
    """
    try:
        topic = state.get("topic", "").strip()
        if not topic:
            return {
                "status": "error",
                "error": "No topic provided.",
            }

        if chroma_manager.is_document_listing_query(topic):
            inventory = chroma_manager.format_document_inventory()
            documents = chroma_manager.get_available_documents()
            return {
                "research_data": inventory,
                "sources": documents,
                "status": "research_complete",
            }

        if _is_report_query(topic.lower().strip()):
            return {
                "status": "error",
                "error": (
                    "Report request was routed to document research instead of report "
                    "generation. Rephrase as e.g. 'Generate a research report on ...' "
                    "or ensure the router prioritizes report intent."
                ),
            }

        document_wide = _is_document_wide_summary_query(topic)
        source_document = None
        comparison_mode = False
        retrieval_debug: dict = {}

        if document_wide:
            retrieved_chunks, sources = chroma_manager.retrieve_all_document_excerpts(
                topic
            )
            if not sources:
                return {
                    "status": "error",
                    "error": "No indexed PDFs found in the vector database.",
                }
        else:
            retrieval = chroma_manager.retrieve_for_query(topic)
            if retrieval.get("status") == "not_found":
                message = retrieval.get("message", "Referenced document(s) not found.")
                debug_text = ""
                retrieval_debug = retrieval.get("retrieval_debug", {})
                if retrieval_debug:
                    debug_text = (
                        "\n\n"
                        + chroma_manager.format_retrieval_debug(retrieval_debug)
                    )
                return {
                    "status": "error",
                    "error": f"{message}{debug_text}",
                    "retrieval_debug": retrieval_debug,
                }

            retrieved_chunks = retrieval["chunks"]
            sources = retrieval["sources"]
            source_document = retrieval.get("source_document")
            comparison_mode = retrieval.get("mode") == "comparison"
            retrieval_debug = retrieval.get("retrieval_debug", {})

            if not retrieved_chunks or not retrieved_chunks.strip():
                return {
                    "status": "error",
                    "error": "No relevant document chunks found in the vector database.",
                }

        if not retrieved_chunks or not retrieved_chunks.strip():
            return {
                "status": "error",
                "error": "No relevant document chunks found in the vector database.",
            }

        analysis_prompt = _build_research_analysis_prompt(
            topic,
            retrieved_chunks,
            document_wide=document_wide,
            comparison_mode=comparison_mode,
        )
        summarized_response = call_openrouter(analysis_prompt)

        response_sections = []
        if retrieval_debug:
            response_sections.append(
                chroma_manager.format_retrieval_debug(retrieval_debug)
            )

        if document_wide:
            response_sections.append(summarized_response)
            response_sections.append(
                _format_sources_referenced(sources).strip()
            )
        else:
            source_lines = "\n".join(f"- {source}" for source in sources)
            response_sections.append(f"**Sources Referenced:**\n{source_lines}")
            response_sections.append(summarized_response)

        summarized_response = "\n\n".join(
            section for section in response_sections if section
        )

        result = {
            "research_data": summarized_response,
            "sources": sources,
            "status": "research_complete",
            "retrieval_debug": retrieval_debug,
        }
        if source_document:
            result["source_document"] = source_document

        return result
    except Exception as e:
        return {
            "status": "error",
            "error": f"Research node error: {e}",
        }

def analysis_node(state: ActorState) -> ActorState:
    """
    Analyze research_data and generate findings, insights, risks, and opportunities.
    """
    research_data = state.get("research_data", None)
    if not research_data:
        return {
            **state,
            "status": "error",
            "error": "No research_data available for analysis.",
        }
    prompt = (
        "Analyze the following research data. For your output, provide:\n"
        "Key Findings:\n"
        "Insights:\n"
        "Risks:\n"
        "Opportunities:\n\n"
        f"Research Data:\n{research_data}"
    )
    try:
        analysis = call_openrouter(prompt)
        return {
            **state,
            "analysis": analysis,
            "status": "analysis_complete",
        }
    except Exception as e:
        return {
            **state,
            "status": "error",
            "error": f"Analysis node error: {e}",
        }

def detect_report_type(topic: str) -> str:
    """Detect requested report type; defaults to academic."""
    query = topic.lower().strip()

    if any(
        phrase in query
        for phrase in (
            "research brief",
            "brief report",
            "summary brief",
        )
    ):
        return "brief"

    if any(
        phrase in query
        for phrase in (
            "executive business report",
            "business report",
            "executive report",
            "consulting report",
            "strategy report",
        )
    ):
        return "executive"

    return "academic"


def _gather_report_source_material(state: ActorState) -> dict:
    """
    Assemble expanded document excerpts and supplemental research for reports.
    """
    topic = state.get("topic", "").strip()
    document_wide = _is_document_wide_summary_query(topic)

    retrieval = chroma_manager.retrieve_for_report(
        topic,
        document_wide=document_wide,
    )
    document_chunks = retrieval.get("chunks", "").strip()
    document_sources = retrieval.get("sources") or []
    document_count = max(retrieval.get("document_count", 0), len(document_sources))
    multi_document = retrieval.get("multi_document", document_count > 1)

    if not document_count and chroma_manager.get_available_documents():
        all_chunks, all_names = chroma_manager.retrieve_all_document_excerpts(topic)
        document_chunks = all_chunks.strip()
        document_sources = all_names
        document_count = len(all_names)
        multi_document = document_count > 1

    state_sources = state.get("sources") or []
    for source in state_sources:
        if source not in document_sources:
            document_sources.append(source)

    return {
        "topic": topic,
        "document_chunks": document_chunks,
        "document_sources": document_sources,
        "document_count": document_count,
        "multi_document": multi_document,
    }


def _report_citation_rules() -> str:
    return (
        "Citation rules:\n"
        "- Cite source PDFs inline using [Source: filename.pdf] immediately after claims.\n"
        "- When synthesizing across documents, attribute each point to the correct source.\n"
        "- Do not invent citations or facts not supported by the materials.\n"
        "- If evidence is thin for a section, state limitations explicitly.\n"
    )


def _count_words(text: str) -> int:
    """Approximate word count for report length enforcement."""
    return len(re.findall(r"\b[\w'-]+\b", text))


def _build_section_prompt(
    *,
    report_format: str,
    report_label: str,
    document_type: str,
    document_type_label: str,
    topic: str,
    generated_date: str,
    source_documents: list[str],
    materials: str,
    section: dict,
    section_index: int,
    section_total: int,
    report_outline: str,
    multi_document: bool,
    is_comparison: bool,
) -> str:
    source_list = "\n".join(f"- {name}" for name in source_documents) or "- None indexed"

    return (
        f"You are writing section {section_index} of {section_total} for a {report_label}.\n\n"
        f"Document Type: {document_type_label}\n"
        f"{tone_for_document_type(document_type)}\n\n"
        f"Research Topic: {topic}\n"
        f"Generated Date: {generated_date}\n"
        f"Source Documents:\n{source_list}\n"
        f"Multi-document report: {'yes' if multi_document else 'no'}\n"
        f"Comparison report: {'yes' if is_comparison else 'no'}\n\n"
        f"Full report outline (other sections are written separately):\n{report_outline}\n\n"
        f"{_report_citation_rules()}\n"
        "MANDATORY WRITING RULES:\n"
        f"- Write ONLY the section: {section['heading']}\n"
        f"- This section ALONE must be at least {section['min_words']} words.\n"
        f"- Write {section['paragraphs']} substantive paragraphs (or subsections with ###).\n"
        "- Expand every point across multiple sentences with analysis and evidence.\n"
        "- Adapt structure to the detected document type; do not force academic sections "
        "onto non-academic documents.\n"
        "- Do NOT include any other report sections.\n"
        "- Do NOT write any preamble, overview, or summary before the section heading.\n"
        "- Automatically create Markdown tables when numerical findings exist in the sources.\n"
        "- State limitations explicitly when evidence is thin.\n\n"
        f"Section-specific instructions:\n{section['instructions']}\n\n"
        f"Begin with the exact heading: {section['heading']}\n\n"
        f"Source Materials:\n\n{materials}"
    )


def _build_section_expansion_prompt(
    *,
    report_type: str,
    topic: str,
    materials: str,
    section: dict,
    existing_text: str,
) -> str:
    current_words = _count_words(existing_text)
    deficit = max(section["min_words"] - current_words, 80)
    return (
        f"The following section is too short ({current_words} words). "
        f"Expand it to at least {section['min_words']} words by adding {deficit}+ words.\n"
        "Add new paragraphs and analysis — do not remove existing content.\n"
        "Maintain professional style with citations [Source: filename.pdf].\n"
        "Add a Markdown table if appropriate.\n"
        f"Section heading: {section['heading']}\n"
        f"Topic: {topic}\n\n"
        f"Current section:\n{existing_text}\n\n"
        f"Source Materials:\n{materials}"
    )


def _missing_required_headings(report: str, specs: list[dict]) -> list[str]:
    report_lower = report.lower()
    missing = []
    for spec in specs:
        heading = spec["heading"].lstrip("#").strip().lower()
        if heading not in report_lower:
            missing.append(spec["heading"])
    return missing


def _generate_report_section(
    *,
    report_format: str,
    report_label: str,
    document_type: str,
    document_type_label: str,
    topic: str,
    generated_date: str,
    source_documents: list[str],
    materials: str,
    section: dict,
    section_index: int,
    section_total: int,
    report_outline: str,
    multi_document: bool,
    is_comparison: bool,
) -> str:
    prompt = _build_section_prompt(
        report_format=report_format,
        report_label=report_label,
        document_type=document_type,
        document_type_label=document_type_label,
        topic=topic,
        generated_date=generated_date,
        source_documents=source_documents,
        materials=materials,
        section=section,
        section_index=section_index,
        section_total=section_total,
        report_outline=report_outline,
        multi_document=multi_document,
        is_comparison=is_comparison,
    )
    text = call_openrouter_for_report(
        prompt,
        max_tokens=8192,
        timeout=180,
    ).strip()

    if _count_words(text) < int(section["min_words"] * 0.75):
        expand_prompt = _build_section_expansion_prompt(
            report_type=report_format,
            topic=topic,
            materials=materials,
            section=section,
            existing_text=text,
        )
        text = call_openrouter_for_report(
            expand_prompt,
            max_tokens=8192,
            timeout=180,
        ).strip()

    return text


def _combine_report_materials(material: dict) -> str:
    sections = [f"### Research Topic\n{material['topic']}"]

    if material["document_chunks"]:
        sections.append(
            f"### Retrieved Document Excerpts\n{material['document_chunks']}"
        )

    return "\n\n".join(sections)


def _section_heading_key(text: str) -> str | None:
    """Extract normalized top-level heading from a section block."""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped.lower()
    return None


def _normalize_report_output(report: str, specs: list[dict]) -> str:
    """
    Remove preamble and duplicate top-level sections from generated report text.
    """
    report = report.strip()
    report = re.split(r"\n---\s*\n+\*\*Report Debug", report, maxsplit=1)[0].strip()

    start_heading = specs[0]["heading"] if specs else "# Title Page"
    start_pattern = re.compile(
        rf"^{re.escape(start_heading)}\s*$",
        re.MULTILINE | re.IGNORECASE,
    )
    start_match = start_pattern.search(report)
    if start_match:
        report = report[start_match.start():].strip()

    parts = re.split(r"(?=^# )", report, flags=re.MULTILINE)
    seen_headings: set[str] = set()
    ordered_parts: list[str] = []

    for part in parts:
        part = part.strip()
        if not part:
            continue
        heading_key = _section_heading_key(part)
        if not heading_key:
            continue
        if heading_key in seen_headings:
            continue
        seen_headings.add(heading_key)
        ordered_parts.append(part)

    if ordered_parts:
        return "\n\n".join(ordered_parts)

    return report


def _assemble_report_sections(
    programmatic_sections: list[str],
    llm_specs: list[dict],
    section_parts: dict[str, str],
) -> str:
    """Assemble final report with programmatic front matter and LLM body."""
    ordered = list(programmatic_sections)
    for spec in llm_specs:
        part = section_parts.get(spec["heading"].lower())
        if part:
            ordered.append(part)
    return "\n\n".join(ordered)


def _generate_long_form_report(
    *,
    report_format: str,
    document_type: str,
    topic: str,
    materials: str,
    source_documents: list[str],
    document_count: int,
    multi_document: bool,
    is_comparison: bool,
) -> tuple[str, dict]:
    """Generate a long-form report section-by-section with enforced word minimums."""
    report_label = REPORT_TYPE_LABELS[report_format]
    document_type_label = DOCUMENT_TYPE_LABELS[document_type]
    generated_date = utc_date_string()
    min_words, _target_words = word_targets(
        document_count,
        document_type,
        report_format,
    )

    title_page = build_title_page(
        topic,
        report_label,
        document_type_label,
        generated_date,
        source_documents,
    )
    metadata = build_report_metadata(
        document_type_label,
        source_documents,
        generated_date,
    )
    programmatic_sections = [title_page, metadata]

    specs = section_specs_for_document_type(
        document_type,
        multi_document,
        is_comparison,
        report_format,
    )
    report_outline = "\n".join(
        ["# Title Page", "# Report Metadata"]
        + [spec["heading"] for spec in specs]
        + ["# References / Sources Used"]
    )

    section_parts: dict[str, str] = {}
    section_stats: list[dict] = []

    for index, spec in enumerate(specs, start=1):
        part = _generate_report_section(
            report_format=report_format,
            report_label=report_label,
            document_type=document_type,
            document_type_label=document_type_label,
            topic=topic,
            generated_date=generated_date,
            source_documents=source_documents,
            materials=materials,
            section=spec,
            section_index=index,
            section_total=len(specs),
            report_outline=report_outline,
            multi_document=multi_document,
            is_comparison=is_comparison,
        )
        section_parts[spec["heading"].lower()] = part.strip()
        section_stats.append(
            {
                "heading": spec["heading"],
                "words": _count_words(part),
            }
        )

    report_so_far = "\n\n".join(section_parts.values())
    missing_headings = _missing_required_headings(report_so_far, specs)
    for index, spec in enumerate(specs, start=1):
        if spec["heading"] not in missing_headings:
            continue
        part = _generate_report_section(
            report_format=report_format,
            report_label=report_label,
            document_type=document_type,
            document_type_label=document_type_label,
            topic=topic,
            generated_date=generated_date,
            source_documents=source_documents,
            materials=materials,
            section=spec,
            section_index=index,
            section_total=len(specs),
            report_outline=report_outline,
            multi_document=multi_document,
            is_comparison=is_comparison,
        )
        section_parts[spec["heading"].lower()] = part.strip()
        section_stats.append(
            {
                "heading": f"{spec['heading']} (regenerated)",
                "words": _count_words(part),
            }
        )

    report = _assemble_report_sections(programmatic_sections, specs, section_parts)
    all_specs = [
        {"heading": "# Title Page"},
        {"heading": "# Report Metadata"},
        *specs,
        {"heading": "# References / Sources Used"},
    ]
    report = _normalize_report_output(report, all_specs)
    report = strip_references_section(report)
    references = build_references_section(report, source_documents)
    report = f"{report}\n\n{references}"

    debug = {
        "pipeline": "adaptive_document_type_report",
        "route": "report_node",
        "report_format": report_format,
        "document_type": document_type,
        "model_requested": REPORT_MODEL,
        "model_used": _last_openrouter_model,
        "sections_planned": len(specs) + 3,
        "sections_generated": ["# Title Page", "# Report Metadata"]
        + [item["heading"] for item in section_stats]
        + ["# References / Sources Used"],
        "section_word_counts": section_stats,
        "word_count": _count_words(report),
        "min_words_required": min_words,
        "is_comparison": is_comparison,
        "multi_document": multi_document,
    }
    return report, debug


def report_node(state: ActorState) -> dict:
    """
    Generate a professional long-form research report in Markdown.
    """
    try:
        topic = state.get("topic", "").strip()
        if not topic:
            return {
                "status": "error",
                "error": "No topic provided for report.",
            }

        material = _gather_report_source_material(state)
        combined_materials = _combine_report_materials(material)

        if not combined_materials.strip():
            return {
                "status": "error",
                "error": "No research context available for report.",
            }

        if not material["document_chunks"]:
            return {
                "status": "error",
                "error": "No indexed PDFs found for report generation.",
            }

        report_format = detect_report_type(topic)
        document_type = detect_document_type(
            topic,
            material["document_sources"],
            material["document_chunks"],
        )
        if report_format == "executive" and document_type not in (
            "academic_paper",
            "mixed",
        ):
            document_type = "business_report"

        is_comparison = chroma_manager.is_comparison_query(topic) or (
            material["multi_document"]
            and any(
                word in topic.lower()
                for word in ("compare", "comparison", "versus", "difference")
            )
        )
        document_count = material["document_count"] or len(material["document_sources"])
        if document_count == 0 and material["document_sources"]:
            document_count = len(material["document_sources"])

        report, report_debug = _generate_long_form_report(
            report_format=report_format,
            document_type=document_type,
            topic=topic,
            materials=combined_materials,
            source_documents=material["document_sources"],
            document_count=max(document_count, 1),
            multi_document=material["multi_document"],
            is_comparison=is_comparison,
        )
        logger.info(
            "Report generated: format=%s document_type=%s words=%s model=%s sections=%s",
            report_debug.get("report_format"),
            report_debug.get("document_type"),
            report_debug.get("word_count"),
            report_debug.get("model_used"),
            report_debug.get("sections_planned"),
        )

        return {
            "report": report,
            "report_type": report_format,
            "document_type": document_type,
            "report_debug": report_debug,
            "intent": "report",
            "sources": material["document_sources"],
            "status": "report_complete",
        }
    except Exception as e:
        return {
            "status": "error",
            "error": f"Report node error: {e}",
        }

def _build_email_context(state: ActorState) -> str:
    """Build email source material from report or available research context."""
    report = state.get("report", "").strip()
    if report:
        return f"### Report\n{report}"

    sections = []

    topic = state.get("topic", "").strip()
    if topic:
        sections.append(f"### Topic\n{topic}")

    research_data = state.get("research_data", "").strip()
    if research_data:
        sections.append(f"### Internal Document Research\n{research_data}")

    web_data = state.get("web_data", "").strip()
    if web_data:
        sections.append(f"### Web Research\n{web_data}")

    analysis = state.get("analysis", "").strip()
    if analysis:
        sections.append(f"### Analysis\n{analysis}")

    return "\n\n".join(sections)


def _parse_email_completion(completion: str) -> dict:
    """Parse subject and body from the LLM email completion."""
    subject = None
    body = None
    lines = completion.splitlines()

    for idx, line in enumerate(lines):
        if line.strip().lower().startswith("subject:"):
            subject = line.split(":", 1)[1].strip()
            for j in range(idx + 1, len(lines)):
                if lines[j].strip().lower().startswith("body:"):
                    body = "\n".join(lines[j + 1:]).strip()
                    break
            if body is None:
                body = "\n".join(lines[idx + 1:]).strip()
            break

    if subject is None and lines:
        subject = lines[0].replace("Subject:", "").strip()
    if body is None and len(lines) > 1:
        body = "\n".join(lines[1:]).strip()

    return {
        "subject": subject or "",
        "body": body or "",
    }


def email_node(state: ActorState) -> dict:
    """
    Generate a professional business email from a report or available research context.
    """
    try:
        context = _build_email_context(state)
        if not context.strip():
            return {
                "status": "error",
                "error": "No report or research context available to generate email.",
            }

        prompt = (
            "You are a professional assistant. Using the source material below, draft a concise "
            "and professional business email to an executive stakeholder.\n"
            "Include:\n"
            "- Subject line suitable for email\n"
            "- Body summarizing the main findings and recommendations, courteous, ready for copy-paste\n"
            "Format:\n"
            "Subject: ...\n"
            "Body:\n"
            "...(email body)...\n\n"
            f"Source Material:\n{context}"
        )

        completion = call_openrouter(prompt)
        email = _parse_email_completion(completion)

        return {
            "email": email,
            "status": "email_complete",
        }
    except Exception as e:
        return {
            "status": "error",
            "error": f"Email node error: {e}",
        }