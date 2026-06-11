import os
from langchain_community.tools.tavily_search import TavilySearchResults

from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
# Load environment variables from .env file
load_dotenv()

# Get Tavily API key from environment variables
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# Function to create a Tavily web search tool
def create_tavily_web_search_tool():
    """
    Creates and returns a TavilySearchResults tool instance using your API key.

    Returns:
        TavilySearchResults: Tool to search the web with Tavily.
    """
    # Initialize the Tavily web search tool with the API key
    tavily_tool = TavilySearchResults(api_key=TAVILY_API_KEY)
    return tavily_tool

# ---------------------------
# Example: Run a simple web search
if __name__ == "__main__":
    # Create the search tool
    search_tool = create_tavily_web_search_tool()

    # Define a search query
    query = "What is the latest news on artificial intelligence?"

    # Run the search and display the results
    results = search_tool.run(query)
    print("Search Results:")
    print(results)
    # ----------------------------------------------------------
    # Vector Database Retrieval Tool using ChromaDB and HuggingFace Embeddings
    # ----------------------------------------------------------

    from langchain_community.vectorstores import Chroma
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_core.tools import Tool

    # Function to create a vector retrieval tool for internal document search
    def create_vector_retrieval_tool():
        """
        Creates and returns a Tool-compatible vector retrieval tool.
        
        Uses a ChromaDB vector store and HuggingFace embeddings to search internal docs.

        Returns:
            Tool: A LangChain Tool that retrieves top relevant document chunks.
        """

        # 1. Set the persist directory to where the ChromaDB is stored
        persist_directory = os.path.abspath(os.path.join(os.path.dirname(__file__), "../phase1/vectordb"))

        # 2. Initialize HuggingFace embeddings (this will download models on first run)
        embeddings = HuggingFaceEmbeddings()

        # 3. Load the ChromaDB vector store with the embeddings
        vectordb = Chroma(
            persist_directory=persist_directory,
            embedding_function=embeddings,
        )

        # 4. Define a function that takes a query and returns the top relevant document chunks
        def search_internal_docs(query: str) -> str:
            """
            Searches the vector database for relevant documents.
            Args:
                query (str): The user's search query.
            Returns:
                str: Concatenated relevant document chunks.
            """
            # Retrieve top 3 relevant documents/chunks for simplicity
            docs = vectordb.similarity_search(query, k=3)
            if not docs:
                return "No relevant internal documents found."
            # Concatenate the chunk texts
            contents = "\n---\n".join([doc.page_content for doc in docs])
            return f"Top relevant internal documents:\n{contents}"

        # 5. Wrap the function in a LangChain Tool to be compatible with agents
        tool = Tool(
            name="InternalDocumentSearch",
            description="Searches your internal document database for relevant information.",
            func=search_internal_docs,
            coroutine=None,
        )
        return tool

    # ----------------------------------------------------------
    # Example: Run a simple vector retrieval query
    if __name__ == "__main__":
        # Create the vector retrieval tool
        vector_tool = create_vector_retrieval_tool()
        
        # Define a sample query
        test_query = "How do I reset my company email password?"

        # Run the retrieval and display results
        print("\nVector Retrieval Results:")
        print(vector_tool.run(test_query))
        from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.tools import Tool

# Create vector retrieval tool
def create_vector_retrieval_tool():

    # Load embedding model
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Load ChromaDB from Phase 1
    db = Chroma(
        persist_directory="../phase1/vectordb",
        embedding_function=embedding_model
    )

    # Retrieval function
    def search_documents(query: str):

        results = db.similarity_search(query, k=3)

        combined_text = "\n\n".join(
            [doc.page_content for doc in results]
        )

        return combined_text

    # Convert into LangChain Tool
    vector_tool = Tool(
        name="VectorDatabaseSearch",
        description="Searches internal PDFs and research documents.",
        func=search_documents
    )

    return vector_tool