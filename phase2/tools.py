import os

from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.vectorstores import Chroma
from langchain_core.tools import Tool

load_dotenv()

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")


def create_tavily_web_search_tool():
    """
    Returns a TavilySearchResults tool using the Tavily API key.
    """
    return TavilySearchResults(api_key=TAVILY_API_KEY)


def create_vector_retrieval_tool():
    """
    Returns a LangChain Tool for retrieving top internal document chunks.
    Uses Phase 1-compatible ChromaDB persistence and embedding setup.
    """
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    persist_directory = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../phase1/vectordb")
    )
    db = Chroma(
        persist_directory=persist_directory,
        embedding_function=embedding_model,
    )

    def search_documents(query: str):
        results = db.similarity_search(query, k=3)
        combined_text = "\n\n".join(doc.page_content for doc in results)
        return combined_text

    vector_tool = Tool(
        name="VectorDatabaseSearch",
        description="Searches internal PDFs and research documents.",
        func=search_documents,
    )
    return vector_tool


if __name__ == "__main__":
    search_tool = create_tavily_web_search_tool()
    query = "What is the latest news on artificial intelligence?"
    print("Search Results:")
    print(search_tool.run(query))

    vector_tool = create_vector_retrieval_tool()
    test_query = "How do I reset my company email password?"
    print("\nVector Retrieval Results:")
    print(vector_tool.run(test_query))
