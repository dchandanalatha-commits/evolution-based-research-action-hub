from typing import NotRequired, TypedDict


class ActorState(TypedDict):
    """
    Shared state passed between LangGraph nodes in the Phase 3 Actor workflow.

    Fields are populated sequentially as the graph executes:
    topic -> research_data -> analysis -> report -> email
    """

    topic: str
    research_data: NotRequired[str]
    analysis: NotRequired[str]
    report: NotRequired[str]
    email: NotRequired[str]
    sources: NotRequired[list]
    status: NotRequired[str]
    error: NotRequired[str]