import os
import shutil

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

DATA_PATH = "data"
DB_PATH = "vectordb"


def run_ingestion(data_path: str = DATA_PATH, db_path: str = DB_PATH) -> dict:
    """
    Load PDFs from data_path, chunk them, and rebuild the ChromaDB at db_path.
    """
    os.makedirs(data_path, exist_ok=True)

    pdf_files = [file for file in os.listdir(data_path) if file.lower().endswith(".pdf")]
    if not pdf_files:
        return {
            "pdf_count": 0,
            "page_count": 0,
            "chunk_count": 0,
        }

    documents = []
    for file_name in pdf_files:
        pdf_path = os.path.join(data_path, file_name)
        loader = PyPDFLoader(pdf_path)
        documents.extend(loader.load())

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
    )
    chunks = text_splitter.split_documents(documents)

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    if os.path.exists(db_path):
        shutil.rmtree(db_path)

    Chroma.from_documents(
        chunks,
        embedding_model,
        persist_directory=db_path,
    )

    return {
        "pdf_count": len(pdf_files),
        "page_count": len(documents),
        "chunk_count": len(chunks),
    }


if __name__ == "__main__":
    print("Loading PDF documents...")
    result = run_ingestion()
    print(f"Processed {result['pdf_count']} PDF(s).")
    print(f"Loaded {result['page_count']} pages.")
    print(f"Created {result['chunk_count']} chunks.")
    print("Vector database created successfully!")
