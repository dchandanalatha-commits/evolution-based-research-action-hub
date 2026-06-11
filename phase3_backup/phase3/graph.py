from langgraph.graph import END, START, StateGraph

from nodes import analysis_node, email_node, report_node, research_node
from state import ActorState


def build_graph():
    """
    Build and compile the Phase 3 Actor workflow.

    Flow:
        START -> research_node -> analysis_node -> report_node -> email_node -> END
    """
    workflow = StateGraph(ActorState)

    workflow.add_node("research_node", research_node)
    workflow.add_node("analysis_node", analysis_node)
    workflow.add_node("report_node", report_node)
    workflow.add_node("email_node", email_node)

    workflow.add_edge(START, "research_node")
    workflow.add_edge("research_node", "analysis_node")
    workflow.add_edge("analysis_node", "report_node")
    workflow.add_edge("report_node", "email_node")
    workflow.add_edge("email_node", END)

    return workflow.compile()


# Compiled graph ready for invocation once node logic is implemented.
graph = build_graph()
