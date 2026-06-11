import os
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

from sentence_transformers import CrossEncoder
from rank_bm25 import BM25Okapi

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

import tempfile
import shutil
from uuid import uuid4
import streamlit as st

from dotenv import load_dotenv
from openai import OpenAI

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

from sentence_transformers import CrossEncoder
from rank_bm25 import BM25Okapi

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="ResearchHub AI",
    page_icon="🧠",
    layout="wide"
)

st.markdown("""
<style>

.main {
    padding-top: 1rem;
}

.stChatMessage {
    border-radius: 12px;
}

div[data-testid="stMetric"] {
    padding: 10px;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)
# =====================================================
# ENVIRONMENT
# =====================================================

load_dotenv()
# =====================================================
# TITLE
# =====================================================

st.title("🧠 ResearchHub AI")

st.caption(
    "Advanced Research Assistant powered by Hybrid Search, Re-ranking and OpenRouter"
)

# =====================================================
# OPENROUTER CLIENT
# =====================================================

client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)

# =====================================================
# EMBEDDINGS
# =====================================================

@st.cache_resource
def load_embedding_model():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

embedding_model = load_embedding_model()

# =====================================================
# RERANKER
# =====================================================

@st.cache_resource
def load_reranker():
    return CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )

reranker = load_reranker()

# =====================================================
# VECTOR DATABASE
# =====================================================

@st.cache_resource
def load_database():

    db = Chroma(
        persist_directory="vectordb",
        embedding_function=embedding_model
    )

    return db

db = load_database()

# =====================================================
# LOAD DOCUMENTS FOR BM25
# =====================================================

@st.cache_resource
def load_bm25():

    docs = db.similarity_search("", k=100)

    corpus = [
        doc.page_content.split()
        for doc in docs
    ]

    bm25_model = BM25Okapi(corpus)

    return docs, bm25_model

all_docs, bm25 = load_bm25()

# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.title("🧠 ResearchHub AI")

    st.markdown("---")

    st.subheader("System")

    st.metric(
        "Documents",
        len(all_docs)
    )

    st.metric(
        "Retrieved Chunks",
        len(all_docs)
    )

    st.markdown("---")

    st.subheader("Pipeline")

    st.success("ChromaDB")

    st.success("Hybrid Search")

    st.success("CrossEncoder")

    st.success("Gemma 4")

    st.markdown("---")

    st.caption(
        "Phase 1 - Advanced RAG System"
    )

    st.info("""
✅ Multi-PDF Retrieval

✅ Hybrid Search

✅ Re-ranking

✅ Source Attribution

✅ OpenRouter Answers
""")
# =====================================================
# CHAT HISTORY
# =====================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

# =====================================================
# USER INPUT
# =====================================================

query = st.chat_input(
    "Ask a question about your documents..."
)

if query:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": query
        }
    )

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):

        with st.spinner("Searching documents..."):

            # =========================================
            # VECTOR SEARCH
            # =========================================

            vector_results = db.similarity_search(
                query,
                k=10
            )

            # =========================================
            # BM25 SEARCH
            # =========================================

            tokenized_query = query.split()

            bm25_scores = bm25.get_scores(
                tokenized_query
            )

            top_indices = sorted(
                sorted(
                    range(len(bm25_scores)),
                    key=lambda i: bm25_scores[i],
                    reverse=True
                )
           
            )[:10]

            bm25_results = [
                all_docs[i]
                for i in top_indices
            ]

            # =========================================
            # COMBINE RESULTS
            # =========================================

            combined_results = (
                vector_results +
                bm25_results
            )

            unique_docs = []
            seen = set()

            for doc in combined_results:

                content = doc.page_content

                if content not in seen:

                    seen.add(content)

                    unique_docs.append(doc)

            # =========================================
            # RERANK
            # =========================================

            pairs = [

                [query, doc.page_content]

                for doc in unique_docs
            ]

            scores = reranker.predict(
                pairs
            )

            confidence = float(max(scores))

            scored_results = list(
                zip(scores, unique_docs)
            )

            scored_results.sort(
                key=lambda x: x[0],
                reverse=True
            )

            results = [

                doc

                for score, doc

                in scored_results[:3]
            ]

            # =========================================
            # CONTEXT
            # =========================================

            context = "\n\n".join(

                [
                    doc.page_content
                    for doc in results
                ]

            )

            # =========================================
            # PROMPT
            # =========================================

            prompt = f"""
You are an expert research assistant.

Answer only using the provided context.

If the answer is not available in the context,
say so clearly.

Provide a structured answer.

Context:
{context}

Question:
{query}
"""

            # =========================================
            # LLM RESPONSE
            # =========================================

            response = client.chat.completions.create(
                model="google/gemma-4-31b-it:free",
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            )

            answer = (
                response
                .choices[0]
                .message
                .content
            )

            st.markdown(answer)

            st.metric(
                "Confidence Score",
                f"{confidence:.2f}"
            )

            st.markdown("---")

            st.subheader("📚 Sources")

            for i, doc in enumerate(
                results,
                1
            ):

                with st.expander(
                    f"Source {i}"
                ):

                    st.write(
                        "Metadata"
                    )

                    st.json(
                        doc.metadata
                    )

                    st.write(
                        "Preview"
                    )

                    st.write(
                        doc.page_content[:600]
                    )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )