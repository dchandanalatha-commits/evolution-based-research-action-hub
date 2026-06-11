"""Document-type-aware report templates and post-processing helpers."""

import re
from collections import defaultdict
from datetime import datetime, timezone

DOCUMENT_TYPE_LABELS = {
    "academic_paper": "Academic Paper",
    "resume": "Resume",
    "business_report": "Business Report",
    "technical_document": "Technical Document",
    "policy_document": "Policy Document",
    "mixed": "Mixed Documents",
}

RESUME_FILENAME_SIGNALS = ("resume", "curriculum", "_cv", "cv_", " cv.")
POLICY_FILENAME_SIGNALS = ("policy", "regulation", "compliance", "guideline", "ordinance")
TECHNICAL_FILENAME_SIGNALS = (
    "technical",
    "specification",
    "spec_",
    "manual",
    "architecture",
    "api_",
    "_api",
)
BUSINESS_FILENAME_SIGNALS = (
    "business",
    "financial",
    "annual",
    "quarterly",
    "market",
    "strategy",
    "temjournal",
)
ACADEMIC_FILENAME_SIGNALS = (
    "journal",
    "paper",
    "research",
    "study",
    "thesis",
    "proceedings",
    "jucs",
    "ej1",
    "article",
)

PROGRAMMATIC_HEADINGS = {
    "# title page",
    "# report metadata",
    "# references / sources used",
}


def _classify_filename(filename: str) -> str | None:
    """Infer document type from a filename."""
    name = filename.lower()
    if any(signal in name for signal in RESUME_FILENAME_SIGNALS):
        return "resume"
    if any(signal in name for signal in POLICY_FILENAME_SIGNALS):
        return "policy_document"
    if any(signal in name for signal in TECHNICAL_FILENAME_SIGNALS):
        return "technical_document"
    if any(signal in name for signal in ACADEMIC_FILENAME_SIGNALS):
        return "academic_paper"
    if any(signal in name for signal in BUSINESS_FILENAME_SIGNALS):
        return "business_report"
    return None


def _score_content_type(content: str) -> dict[str, float]:
    """Score document types from excerpt text."""
    scores: dict[str, float] = defaultdict(float)
    sample = content.lower()[:12000]

    resume_terms = (
        r"\b(resume|curriculum vitae|work experience|employment history|"
        r"professional objective|linkedin|github|skills)\b"
    )
    academic_terms = (
        r"\b(abstract|methodology|literature review|hypothesis|"
        r"bibliography|doi|journal|peer.review|citation)\b"
    )
    policy_terms = (
        r"\b(policy|regulation|compliance|stakeholder|mandate|"
        r"provision|statute|governance)\b"
    )
    technical_terms = (
        r"\b(architecture|implementation|api|system design|"
        r"specification|protocol|deployment|configuration)\b"
    )
    business_terms = (
        r"\b(revenue|market|strategy|roi|stakeholder|"
        r"quarterly|financial|operational|kpi)\b"
    )

    if re.search(resume_terms, sample):
        scores["resume"] += 2.0
    if re.search(academic_terms, sample):
        scores["academic_paper"] += 2.0
    if re.search(policy_terms, sample):
        scores["policy_document"] += 2.0
    if re.search(technical_terms, sample):
        scores["technical_document"] += 2.0
    if re.search(business_terms, sample):
        scores["business_report"] += 1.5

    if re.search(r"\b\d+(\.\d+)?%?\b", sample):
        scores["business_report"] += 0.3
        scores["technical_document"] += 0.3

    return scores


def detect_document_type(
    topic: str,
    source_documents: list[str],
    document_chunks: str,
) -> str:
    """
    Detect the primary document type for report template selection.

    Returns one of: academic_paper, resume, business_report, technical_document,
    policy_document, mixed.
    """
    query = topic.lower()
    query_boosts = {
        "resume": ("resume", "curriculum vitae", " cv", "cv "),
        "academic_paper": ("research paper", "academic paper", "journal", "thesis"),
        "business_report": ("business report", "market analysis", "financial"),
        "technical_document": ("technical document", "specification", "architecture"),
        "policy_document": ("policy document", "regulation", "compliance"),
    }
    scores: dict[str, float] = defaultdict(float)

    for doc_type, phrases in query_boosts.items():
        if any(phrase in query for phrase in phrases):
            scores[doc_type] += 3.0

    filename_types = []
    for filename in source_documents:
        inferred = _classify_filename(filename)
        if inferred:
            filename_types.append(inferred)
            scores[inferred] += 2.0

    content_scores = _score_content_type(document_chunks)
    for doc_type, value in content_scores.items():
        scores[doc_type] += value

    if len(source_documents) > 1:
        unique_filename_types = set(filename_types)
        if len(unique_filename_types) > 1:
            return "mixed"
        if len(scores) >= 2:
            ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
            if len(ranked) >= 2 and ranked[0][1] > 0 and ranked[1][1] > 0:
                if ranked[0][1] - ranked[1][1] < 1.0:
                    return "mixed"

    if scores:
        best_type, best_score = max(scores.items(), key=lambda item: item[1])
        if best_score > 0:
            return best_type

    if len(source_documents) > 1:
        return "mixed"

    return "business_report"


def build_title_page(
    topic: str,
    report_type_label: str,
    document_type_label: str,
    generated_date: str,
    source_documents: list[str],
) -> str:
    """Structured title page with no explanatory paragraphs."""
    title = topic.strip()
    if len(title) > 140:
        title = f"{title[:137]}..."

    source_lines = "\n".join(f"- {name}" for name in source_documents) or "- None"
    return (
        "# Title Page\n\n"
        f"**Report Title:** {title}\n"
        f"**Report Type:** {report_type_label}\n"
        f"**Document Type:** {document_type_label}\n"
        f"**Generated Date:** {generated_date}\n\n"
        f"**Source Documents:**\n{source_lines}"
    )


def build_report_metadata(
    document_type_label: str,
    source_documents: list[str],
    generated_date: str,
) -> str:
    """Report metadata table."""
    source_list = ", ".join(source_documents) if source_documents else "None"
    return (
        "# Report Metadata\n\n"
        "| Field | Value |\n"
        "|-------|-------|\n"
        f"| Document Type | {document_type_label} |\n"
        f"| Sources Analyzed | {len(source_documents)} |\n"
        f"| Source Documents | {source_list} |\n"
        f"| Generated Date | {generated_date} |"
    )


def strip_references_section(report: str) -> str:
    """Remove LLM-generated references so they can be rebuilt deduplicated."""
    parts = re.split(r"(?=^# )", report, flags=re.MULTILINE)
    kept = []
    for part in parts:
        heading = part.splitlines()[0].strip().lower() if part.strip() else ""
        if heading.startswith("# references"):
            continue
        kept.append(part.strip())
    return "\n\n".join(part for part in kept if part)


def build_references_section(report: str, source_documents: list[str]) -> str:
    """Build a deduplicated references section from sources and inline citations."""
    cited: list[str] = []
    for match in re.findall(r"\[Source:\s*([^\]]+)\]", report, re.IGNORECASE):
        cited.append(match.strip())

    seen_lower: set[str] = set()
    ordered: list[str] = []

    for name in list(source_documents) + cited:
        normalized = name.strip()
        if not normalized:
            continue
        key = normalized.lower()
        if key in seen_lower:
            continue
        seen_lower.add(key)
        ordered.append(normalized)

    lines = "\n".join(f"- {name}" for name in ordered) or "- None"
    return f"# References / Sources Used\n\n{lines}"


def _section(
    heading: str,
    min_words: int,
    paragraphs: str,
    instructions: str,
) -> dict:
    return {
        "heading": heading,
        "min_words": min_words,
        "paragraphs": paragraphs,
        "instructions": instructions,
    }


def _executive_highlights_section() -> dict:
    return _section(
        "# Executive Highlights",
        200,
        "3-5",
        (
            "Bullet or short-paragraph highlights of the most decision-relevant insights. "
            "Use Markdown tables if numerical findings are present in the sources."
        ),
    )


def _closing_sections() -> list[dict]:
    return [
        _section(
            "# Conclusion",
            150,
            "3-4",
            "Synthesize key takeaways and final implications grounded in the sources.",
        ),
    ]


def _comparison_sections() -> list[dict]:
    return [
        _section(
            "# Comparative Analysis",
            300,
            "5-7",
            (
                "Use these subsections:\n"
                "### Comparison Table (Markdown table across documents)\n"
                "### Similarities\n"
                "### Differences\n"
                "### Strengths\n"
                "### Weaknesses\n"
                "Include numerical data in the comparison table when available."
            ),
        ),
    ]


def _multi_document_sections() -> list[dict]:
    return [
        _section(
            "# Cross-Document Analysis",
            280,
            "5-6",
            (
                "Use these subsections:\n"
                "### Common Themes\n"
                "### Contradictions\n"
                "### Unique Findings\n"
                "### Cross-Document Synthesis\n"
                "Use Markdown tables when numerical or categorical comparisons help."
            ),
        ),
    ]


def _resume_sections() -> list[dict]:
    return [
        _executive_highlights_section(),
        _section(
            "# Profile Overview",
            180,
            "3-4",
            "Summarize the candidate's profile, career focus, and positioning.",
        ),
        _section(
            "# Skills & Competencies",
            200,
            "3-5",
            "Organize skills by category. Use a Markdown table if multiple skill groups exist.",
        ),
        _section(
            "# Experience Highlights",
            250,
            "4-6",
            "Discuss roles, responsibilities, and measurable achievements with citations.",
        ),
        _section(
            "# Education & Credentials",
            150,
            "2-4",
            "Cover education, certifications, and credentials evident in the resume.",
        ),
        _section(
            "# Strengths & Development Areas",
            180,
            "3-4",
            "Balanced evaluation of strengths and areas for development.",
        ),
        _section(
            "# Recommendations",
            150,
            "2-3",
            "Practical recommendations for hiring, role fit, or career positioning.",
        ),
    ] + _closing_sections()


def _academic_paper_sections() -> list[dict]:
    return [
        _executive_highlights_section(),
        _section(
            "# Background & Context",
            220,
            "4-5",
            "Establish research context and significance.",
        ),
        _section(
            "# Research Objectives",
            150,
            "3",
            "State objectives evident from the source material.",
        ),
        _section(
            "# Literature Review",
            300,
            "5-6",
            (
                "Synthesize themes, prior work, and key concepts. "
                "Use a Markdown table mapping themes to sources when useful."
            ),
        ),
        _section(
            "# Methodology Analysis",
            250,
            4,
            "Analyze methods, data collection, and evaluation techniques in the sources.",
        ),
        _section(
            "# Key Findings",
            350,
            "6-8",
            (
                "Detailed findings with ### subsections. "
                "Create Markdown tables automatically when numerical results exist."
            ),
        ),
        _section(
            "# Critical Evaluation",
            220,
            "4",
            "Cover strengths, weaknesses, and limitations.",
        ),
        _section(
            "# Research Gaps",
            180,
            "3",
            "Identify evidence or methodology gaps.",
        ),
        _section(
            "# Practical Applications",
            180,
            "3",
            "Discuss industry, education, and business applications.",
        ),
        _section(
            "# Recommendations",
            180,
            "3",
            "Actionable recommendations grounded in findings.",
        ),
        _section(
            "# Future Research Directions",
            150,
            "3",
            "Propose follow-on research questions.",
        ),
    ] + _closing_sections()


def _business_report_sections() -> list[dict]:
    return [
        _executive_highlights_section(),
        _section(
            "# Business Context",
            220,
            "4-5",
            "Describe market, organizational, or operational context.",
        ),
        _section(
            "# Key Metrics & Data",
            200,
            "3-5",
            (
                "Present quantitative findings in Markdown tables when numbers appear "
                "in the source documents."
            ),
        ),
        _section(
            "# Key Findings",
            300,
            "5-7",
            "Evidence-based business findings with ### subsections and citations.",
        ),
        _section(
            "# Risk & Opportunity Assessment",
            200,
            "3-4",
            "Discuss risks, constraints, and opportunities.",
        ),
        _section(
            "# Strategic Recommendations",
            200,
            "3-4",
            "Short-, medium-, and long-term recommendations.",
        ),
    ] + _closing_sections()


def _technical_document_sections() -> list[dict]:
    return [
        _executive_highlights_section(),
        _section(
            "# Technical Overview",
            200,
            "3-4",
            "Summarize purpose, scope, and technical domain.",
        ),
        _section(
            "# Architecture & Methods",
            250,
            "4-5",
            "Explain architecture, design, or methodological approach.",
        ),
        _section(
            "# Specifications & Key Data",
            220,
            "3-5",
            "Use Markdown tables for specifications, metrics, or parameters when present.",
        ),
        _section(
            "# Implementation & Operational Notes",
            220,
            "4",
            "Cover implementation details, dependencies, and operational considerations.",
        ),
        _section(
            "# Findings & Implications",
            220,
            "4",
            "Technical findings and their implications.",
        ),
        _section(
            "# Recommendations",
            150,
            "2-3",
            "Technical or operational recommendations.",
        ),
    ] + _closing_sections()


def _policy_document_sections() -> list[dict]:
    return [
        _executive_highlights_section(),
        _section(
            "# Policy Context",
            200,
            "3-4",
            "Explain the policy domain and why the document matters.",
        ),
        _section(
            "# Scope & Objectives",
            180,
            "3",
            "Define scope, objectives, and intended audience.",
        ),
        _section(
            "# Key Provisions",
            280,
            "5-6",
            "Summarize major provisions with citations. Use tables for structured requirements.",
        ),
        _section(
            "# Stakeholder Impact",
            200,
            "3-4",
            "Analyze impacts on relevant stakeholders.",
        ),
        _section(
            "# Compliance & Risk Considerations",
            200,
            "3-4",
            "Discuss compliance obligations, risks, and controls.",
        ),
        _section(
            "# Recommendations",
            180,
            "3",
            "Policy implementation or compliance recommendations.",
        ),
    ] + _closing_sections()


def _mixed_document_sections() -> list[dict]:
    return [
        _executive_highlights_section(),
        _section(
            "# Document Overview",
            250,
            "4-6",
            "Provide a per-document overview with ### subsections per source file.",
        ),
        _section(
            "# Key Findings",
            300,
            "5-7",
            (
                "Synthesize findings across heterogeneous documents. "
                "Use Markdown tables for numerical comparisons."
            ),
        ),
        _section(
            "# Integrated Analysis",
            250,
            "4-5",
            "Analyze how the documents relate, conflict, or complement each other.",
        ),
        _section(
            "# Recommendations",
            180,
            "3",
            "Cross-document recommendations grounded in evidence.",
        ),
    ] + _closing_sections()


def section_specs_for_document_type(
    document_type: str,
    multi_document: bool,
    is_comparison: bool,
    report_format: str,
) -> list[dict]:
    """
    Return LLM-generated section specs for the detected document type.

    Title page, metadata, and references are built programmatically elsewhere.
    """
    builders = {
        "resume": _resume_sections,
        "academic_paper": _academic_paper_sections,
        "business_report": _business_report_sections,
        "technical_document": _technical_document_sections,
        "policy_document": _policy_document_sections,
        "mixed": _mixed_document_sections,
    }
    specs = list(builders.get(document_type, _business_report_sections)())

    if multi_document and document_type != "mixed" and not is_comparison:
        specs.extend(_multi_document_sections())
    if is_comparison:
        specs.extend(_comparison_sections())

    if report_format == "brief":
        for spec in specs:
            spec["min_words"] = max(int(spec["min_words"] * 0.55), 80)

    return specs


def word_targets(document_count: int, document_type: str, report_format: str) -> tuple[int, int]:
    """Minimum and target word counts by document shape."""
    multi = document_count > 1
    if report_format == "brief":
        return (800, 1200) if not multi else (1200, 1800)

    if document_type == "resume":
        return (1000, 1600) if not multi else (1400, 2200)
    if document_type == "academic_paper":
        return (1500, 2500) if not multi else (2500, 4500)
    if document_type == "mixed":
        return (1400, 2200) if not multi else (2200, 4000)

    return (1200, 2000) if not multi else (2000, 3500)


def tone_for_document_type(document_type: str) -> str:
    """Writing tone guidance for the detected document type."""
    tones = {
        "resume": (
            "Tone: Professional HR and talent-advisory style. Focus on profile, skills, "
            "experience, and fit. Do not use academic literature-review framing."
        ),
        "academic_paper": (
            "Tone: Formal academic research writing — analytical, evidence-based, and suitable "
            "for scholarly review."
        ),
        "business_report": (
            "Tone: Executive business writing — clear, strategic, and insight-driven."
        ),
        "technical_document": (
            "Tone: Technical professional writing — precise, structured, and implementation-aware."
        ),
        "policy_document": (
            "Tone: Policy and governance writing — precise, stakeholder-aware, and compliance-focused."
        ),
        "mixed": (
            "Tone: Professional synthesis across heterogeneous documents. "
            "Adapt language to each source without forcing academic structure."
        ),
    }
    return tones.get(document_type, tones["business_report"])


def utc_date_string() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")
