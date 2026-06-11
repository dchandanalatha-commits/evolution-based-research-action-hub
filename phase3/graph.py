from langgraph.graph import END, START, StateGraph

from nodes import (
    chat_node,
    email_node,
    report_node,
    research_node,
    router_node,
    web_search_node,
)
from state import ActorState


def route_by_intent(state: ActorState) -> str:
    """Map router intent to the next graph node."""
    return state.get("intent", "chat")


workflow = StateGraph(ActorState)

workflow.add_node("router", router_node)
workflow.add_node("chat", chat_node)
workflow.add_node("research", research_node)
workflow.add_node("web_search", web_search_node)
workflow.add_node("report", report_node)
workflow.add_node("email", email_node)

workflow.add_edge(START, "router")
workflow.add_conditional_edges(
    "router",
    route_by_intent,
    {
        "chat": "chat",
        "documents": "research",
        "web": "web_search",
        "report": "report",
        "email": "email",
    },
)

workflow.add_edge("chat", END)
workflow.add_edge("research", END)
workflow.add_edge("web_search", END)
workflow.add_edge("report", END)
workflow.add_edge("email", END)

graph = workflow.compile()
