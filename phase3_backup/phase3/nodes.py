import os
import requests
from state import ActorState
from tools import create_vector_retrieval_tool, create_tavily_web_search_tool

vector_tool = create_vector_retrieval_tool()
web_tool = create_tavily_web_search_tool()

def research_node(state: ActorState) -> ActorState:
    """
    Fetch research data for the given topic using retrieval and web search tools.
    """
    topic = state.get("topic", "")
    if not topic:
        return {
            **state,
            "status": "error",
            "error": "No topic provided to research_node."
        }

    # Try to retrieve from vector db first
    sources = []
    try:
        retrieved = vector_tool.run(topic)
        research_data = retrieved.get("context", "")
        sources.extend(retrieved.get("sources", []))
    except Exception as e:
        research_data = ""
    
    # If insufficient, fallback to web search
    if not research_data or len(research_data.strip()) < 30:
        try:
            web_results = web_tool.run(topic)
            research_data += f"\n[Web Search]\n{web_results}"
            sources.append("web_search")
        except Exception as e:
            return {
                **state,
                "status": "error",
                "error": f"Research failed: {e}"
            }
    
    return {
        **state,
        "research_data": research_data.strip(),
        "sources": sources,
        "status": "complete"
    }

def analysis_node(state: ActorState) -> ActorState:
    """
    Perform analysis on the research data.
    """
    topic = state.get("topic", "")
    research_data = state.get("research_data", "")
    if not research_data:
        return {
            **state,
            "status": "error",
            "error": "No research data to analyze."
        }

    # Simple placeholder "analysis"
    analysis = (
        f"Analysis for '{topic}':\n"
        f"The research data gathered consists of the following key points:\n"
        f"{research_data[:500]}\n\n"
        f"(Summary automatically generated.)"
    )

    return {
        **state,
        "analysis": analysis,
        "status": "complete"
    }

def report_node(state: ActorState) -> ActorState:
    """
    Generate a report from the analysis.
    """
    topic = state.get("topic", "")
    analysis = state.get("analysis", "")
    if not analysis:
        return {
            **state,
            "status": "error",
            "error": "No analysis data to write report."
        }
    
    report = (
        f"Report on '{topic}':\n\n"
        f"{analysis}\n\n"
        f"End of Report."
    )

    return {
        **state,
        "report": report,
        "status": "complete"
    }

def email_node(state: ActorState) -> ActorState:
    """
    Placeholder for sending the final report via email.
    """
    # To be implemented
    return state