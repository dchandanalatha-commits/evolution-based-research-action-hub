from typing import TypedDict, NotRequired


class ActorState(TypedDict):
    topic: str
    intent: NotRequired[str]
    chat_response: NotRequired[str]
    response: NotRequired[str]

    research_data: NotRequired[str]
    web_data: NotRequired[str]
    analysis: NotRequired[str]
    report: NotRequired[str]
    report_type: NotRequired[str]
    document_type: NotRequired[str]
    report_debug: NotRequired[dict]
    email: NotRequired[str]

    sources: NotRequired[list]
    source_document: NotRequired[str]
    retrieval_debug: NotRequired[dict]
    status: NotRequired[str]
    error: NotRequired[str]