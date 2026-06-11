import difflib
import gc
import os
import re
import time

from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.tools import Tool
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

load_dotenv()

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

VECTOR_SEARCH_K = 10
BM25_SEARCH_K = 10
FINAL_TOP_K = 3
REPORT_CHUNKS_PER_DOC = 10

DOCUMENT_LISTING_PHRASES = (
    "list all uploaded pdfs",
    "list uploaded pdfs",
    "list all pdfs",
    "list all documents",
    "list uploaded documents",
    "what documents are available",
    "which files have been uploaded",
    "which documents have been uploaded",
    "show uploaded documents",
    "show uploaded pdfs",
    "what pdfs are available",
    "what files are uploaded",
    "available documents",
    "uploaded documents",
)

COMPARISON_PATTERNS = (
    r"\bcompare\b",
    r"\bcomparison\b",
    r"\bdifference between\b",
    r"\bversus\b",
    r"\bvs\.?\b",
)


class ChromaManager:
    """
    Single shared ChromaDB client with Phase 1 hybrid retrieval:
    vector search + BM25 + CrossEncoder reranking.
    """

    _instance = None

    def __init__(self) -> None:
        self._store: Chroma | None = None
        self._embedding_model: HuggingFaceEmbeddings | None = None
        self._vector_tool: Tool | None = None
        self._reranker: CrossEncoder | None = None
        self._bm25_docs: list[Document] | None = None
        self._bm25_model: BM25Okapi | None = None

    @classmethod
    def get_instance(cls) -> "ChromaManager":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @staticmethod
    def _get_vectordb_path() -> str:
        return os.path.abspath(
            os.path.join(os.path.dirname(__file__), "../phase1/vectordb")
        )

    def _get_embedding_model(self) -> HuggingFaceEmbeddings:
        if self._embedding_model is None:
            self._embedding_model = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )
        return self._embedding_model

    def _get_reranker(self) -> CrossEncoder:
        if self._reranker is None:
            self._reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        return self._reranker

    def get_store(self) -> Chroma:
        """Return the shared Chroma store, creating it if needed."""
        if self._store is None:
            self._store = Chroma(
                persist_directory=self._get_vectordb_path(),
                embedding_function=self._get_embedding_model(),
            )
        return self._store

    def close(self) -> None:
        """Release the shared Chroma client so the database can be rebuilt."""
        if self._store is not None:
            try:
                client = getattr(self._store, "_client", None)
                if client is not None:
                    if hasattr(client, "clear_system_cache"):
                        client.clear_system_cache()
                    del client
            except Exception:
                pass
            try:
                if hasattr(self._store, "_collection"):
                    del self._store._collection
            except Exception:
                pass
            try:
                del self._store
            except Exception:
                pass

        self._store = None
        self._vector_tool = None
        self._bm25_docs = None
        self._bm25_model = None
        gc.collect()
        time.sleep(0.75)

    def reinitialize(self) -> None:
        """Clear cached clients after rebuild; Chroma opens on next retrieval."""
        self.close()

    def similarity_search(self, query: str, k: int = 3, filter: dict | None = None):
        """Run vector similarity search on the shared Chroma store."""
        if filter:
            return self.get_store().similarity_search(query, k=k, filter=filter)
        return self.get_store().similarity_search(query, k=k)

    def _load_bm25_index(self) -> tuple[list[Document], BM25Okapi]:
        """Build or return the BM25 index over indexed chunks."""
        if self._bm25_docs is not None and self._bm25_model is not None:
            return self._bm25_docs, self._bm25_model

        all_docs = self.get_store().similarity_search("", k=100)
        corpus = [doc.page_content.split() for doc in all_docs]
        self._bm25_docs = all_docs
        self._bm25_model = BM25Okapi(corpus)
        return self._bm25_docs, self._bm25_model

    def _bm25_search(
        self,
        query: str,
        docs: list[Document],
        k: int = BM25_SEARCH_K,
    ) -> list[Document]:
        """Run BM25 search over the provided document list."""
        if not docs:
            return []

        corpus = [doc.page_content.split() for doc in docs]
        bm25_model = BM25Okapi(corpus)
        tokenized_query = query.split()
        bm25_scores = bm25_model.get_scores(tokenized_query)
        top_indices = sorted(
            range(len(bm25_scores)),
            key=lambda index: bm25_scores[index],
            reverse=True,
        )[:k]
        return [docs[index] for index in top_indices]

    def hybrid_retrieve(
        self,
        query: str,
        top_k: int = FINAL_TOP_K,
        k_vector: int = VECTOR_SEARCH_K,
        k_bm25: int = BM25_SEARCH_K,
        source_filter: str | None = None,
    ) -> list[Document]:
        """
        Phase 1 hybrid retrieval:
        1. Vector search (k=10)
        2. BM25 search (k=10)
        3. Deduplicate
        4. CrossEncoder rerank
        5. Return top 3
        """
        if source_filter:
            vector_results = self.similarity_search(
                query,
                k=k_vector,
                filter={"source": source_filter},
            )
        else:
            vector_results = self.similarity_search(query, k=k_vector)

        all_docs, _ = self._load_bm25_index()
        if source_filter:
            scoped_docs = [
                doc
                for doc in all_docs
                if doc.metadata.get("source") == source_filter
            ]
            bm25_results = self._bm25_search(query, scoped_docs, k=k_bm25)
        else:
            bm25_results = self._bm25_search(query, all_docs, k=k_bm25)

        combined_results = vector_results + bm25_results
        unique_docs = []
        seen = set()
        for doc in combined_results:
            content = doc.page_content
            if content not in seen:
                seen.add(content)
                unique_docs.append(doc)

        if not unique_docs:
            return []

        reranker = self._get_reranker()
        pairs = [[query, doc.page_content] for doc in unique_docs]
        scores = reranker.predict(pairs)
        scored_results = sorted(
            zip(scores, unique_docs),
            key=lambda item: item[0],
            reverse=True,
        )
        return [doc for score, doc in scored_results[:top_k]]

    @staticmethod
    def _extract_source_names(documents: list[Document]) -> list[str]:
        """Extract unique source filenames from retrieved documents."""
        sources = []
        for doc in documents:
            source_name = os.path.basename(
                str(doc.metadata.get("source", "internal_document"))
            )
            if source_name not in sources:
                sources.append(source_name)
        return sources

    @staticmethod
    def _format_retrieved_context(documents: list[Document]) -> str:
        """Format retrieved chunks with source attribution for the LLM."""
        sections = []
        for doc in documents:
            source_name = os.path.basename(
                str(doc.metadata.get("source", "internal_document"))
            )
            sections.append(f"[Source: {source_name}]\n{doc.page_content}")
        return "\n\n".join(sections)

    def get_indexed_sources(self) -> list[str]:
        """Return unique indexed document source paths."""
        collection = self.get_store()._collection
        data = collection.get(include=["metadatas"])

        sources = []
        seen = set()
        for metadata in data.get("metadatas") or []:
            if not metadata:
                continue
            source = metadata.get("source")
            if source and source not in seen:
                seen.add(source)
                sources.append(source)

        return sorted(sources)

    def get_available_documents(self) -> list[str]:
        """Return the document inventory from Chroma metadata."""
        documents = [
            os.path.basename(str(source))
            for source in self.get_indexed_sources()
        ]
        return sorted(set(documents))

    def is_document_listing_query(self, query: str) -> bool:
        """Detect requests to list uploaded documents."""
        query_lower = query.lower().strip()

        if any(phrase in query_lower for phrase in DOCUMENT_LISTING_PHRASES):
            return True

        listing_patterns = (
            r"\blist\b.*\b(pdf|pdfs|document|documents|file|files)\b",
            r"\bwhat\b.*\b(document|documents|pdf|pdfs|file|files)\b.*\b(available|uploaded)\b",
            r"\bwhich\b.*\b(file|files|document|documents|pdf|pdfs)\b.*\b(uploaded|available)\b",
            r"\bshow\b.*\b(uploaded|available)\b.*\b(document|documents|pdf|pdfs|file|files)\b",
        )
        return any(re.search(pattern, query_lower) for pattern in listing_patterns)

    def format_document_inventory(self) -> str:
        """Format the uploaded document inventory for display."""
        documents = self.get_available_documents()
        if not documents:
            return "No uploaded PDFs are currently indexed."

        lines = "\n".join(f"- {name}" for name in documents)
        return f"**Uploaded Documents:**\n{lines}"

    def _source_path_for_filename(self, filename: str) -> str | None:
        """Resolve a basename to the full metadata source path."""
        filename_lower = filename.lower()
        for source in self.get_indexed_sources():
            if os.path.basename(str(source)).lower() == filename_lower:
                return source
        return None

    def is_comparison_query(self, query: str) -> bool:
        """Detect whether the user is asking to compare documents."""
        query_lower = query.lower().strip()
        if any(re.search(pattern, query_lower) for pattern in COMPARISON_PATTERNS):
            return True
        if "compare documents" in query_lower or "compare pdfs" in query_lower:
            return True
        return False

    def _extract_comparison_segments(self, query: str) -> list[str]:
        """Extract document name segments from comparison-style queries."""
        patterns = (
            r"\bcompare\s+(.+?)\s+(?:and|with|vs\.?|versus)\s+(.+)",
            r"\bdifference between\s+(.+?)\s+and\s+(.+)",
        )
        segments = []
        query_clean = query.strip().rstrip("?.!")

        for pattern in patterns:
            match = re.search(pattern, query_clean, re.IGNORECASE)
            if match:
                segments.extend([match.group(1).strip(), match.group(2).strip()])
                return segments

        if self.is_comparison_query(query):
            for pdf_match in re.findall(r"([\w\-\.]+\.pdf)", query, re.IGNORECASE):
                segments.append(pdf_match.strip())

        return segments

    def _score_document_mention(self, mention: str, filename: str) -> float:
        """Score how well a query mention matches an indexed filename."""
        mention_norm = mention.lower().strip().rstrip("?.!")
        mention_norm = mention_norm.replace(".pdf", "")
        basename = filename.lower()
        stem, _ = os.path.splitext(basename)
        mention_compact = re.sub(r"[^\w]", "", mention_norm)
        stem_compact = re.sub(r"[^\w]", "", stem)

        if mention_norm == stem or mention_norm == basename:
            return 1.0
        if mention_norm.endswith(".pdf") and mention_norm == basename:
            return 1.0
        if re.search(rf"\b{re.escape(stem)}\b", mention_norm):
            return 0.95
        if mention_compact and mention_compact == stem_compact:
            return 0.93
        if stem in mention_norm or mention_norm in stem:
            return 0.88
        if mention_compact and (mention_compact in stem_compact or stem_compact in mention_compact):
            return max(
                difflib.SequenceMatcher(None, mention_compact, stem_compact).ratio(),
                0.55,
            )
        return difflib.SequenceMatcher(None, mention_norm, stem).ratio()

    def match_documents_in_query(self, query: str) -> list[dict]:
        """
        Match indexed documents referenced in the query.

        Uses explicit .pdf mentions, comparison segments, and stem matching.
        """
        available = self.get_available_documents()
        if not available:
            return []

        explicit_pdfs = re.findall(r"([\w\-\.]+\.pdf)", query, re.IGNORECASE)
        if explicit_pdfs:
            resolved = []
            seen_filenames: set[str] = set()
            for reference in explicit_pdfs:
                reference_lower = reference.lower()
                for filename in available:
                    if filename.lower() != reference_lower:
                        continue
                    if filename in seen_filenames:
                        break
                    seen_filenames.add(filename)
                    resolved.append(
                        {
                            "filename": filename,
                            "source": self._source_path_for_filename(filename),
                            "score": 1.0,
                        }
                    )
                    break
            return resolved

        mentions = []
        mentions.extend(explicit_pdfs)
        mentions.extend(self._extract_comparison_segments(query))

        if not mentions:
            for filename in available:
                stem, _ = os.path.splitext(filename.lower())
                if filename.lower() in query.lower():
                    mentions.append(filename)
                elif re.search(rf"\b{re.escape(stem)}\b", query.lower()):
                    mentions.append(stem)

        best_by_filename: dict[str, dict] = {}
        for mention in mentions:
            for filename in available:
                score = self._score_document_mention(mention, filename)
                if score < 0.55:
                    continue
                existing = best_by_filename.get(filename)
                if existing is None or score > existing["score"]:
                    best_by_filename[filename] = {
                        "filename": filename,
                        "source": self._source_path_for_filename(filename),
                        "score": score,
                    }

        matched = sorted(
            best_by_filename.values(),
            key=lambda item: item["score"],
            reverse=True,
        )

        if len(matched) > 1:
            top_score = matched[0]["score"]
            if top_score >= 0.9:
                matched = [
                    item for item in matched if top_score - item["score"] <= 0.1
                ]

        return matched

    @staticmethod
    def _build_retrieval_debug(
        matched_documents: list[str],
        retrieved_documents: list[str],
        excluded_documents: list[str],
    ) -> dict:
        return {
            "matched_documents": matched_documents,
            "retrieved_documents": retrieved_documents,
            "excluded_documents": excluded_documents,
        }

    @staticmethod
    def format_retrieval_debug(debug: dict) -> str:
        """Format retrieval debug metadata for display."""
        matched = debug.get("matched_documents") or []
        retrieved = debug.get("retrieved_documents") or []
        excluded = debug.get("excluded_documents") or []

        matched_lines = "\n".join(f"- {name}" for name in matched) or "- none"
        retrieved_lines = "\n".join(f"- {name}" for name in retrieved) or "- none"
        excluded_lines = "\n".join(f"- {name}" for name in excluded) or "- none"

        return (
            f"**Matched documents:**\n{matched_lines}\n\n"
            f"**Retrieved documents:**\n{retrieved_lines}\n\n"
            f"**Excluded documents:**\n{excluded_lines}"
        )

    def _retrieve_scoped_documents(
        self,
        query: str,
        matched_documents: list[dict],
        top_k: int = FINAL_TOP_K,
    ) -> tuple[str, list[str], list[Document]]:
        """Retrieve hybrid-ranked chunks independently for each matched document."""
        sections = []
        all_documents: list[Document] = []
        retrieved_names = []

        for match in matched_documents:
            source = match["source"]
            filename = match["filename"]
            if not source:
                continue

            documents = self.hybrid_retrieve(
                query,
                top_k=top_k,
                source_filter=source,
            )
            if not documents:
                continue

            retrieved_names.append(filename)
            all_documents.extend(documents)
            sections.append(
                f"### Document: {filename}\n\n"
                f"{self._format_retrieved_context(documents)}"
            )

        return "\n\n".join(sections), retrieved_names, all_documents

    def retrieve_for_query(self, query: str, top_k: int = FINAL_TOP_K) -> dict:
        """
        Retrieve document context using scoped hybrid search.

        When documents are explicitly referenced, retrieval is constrained to
        only those PDFs. Comparison queries retrieve each document independently.
        """
        available = self.get_available_documents()
        explicit_pdfs = re.findall(r"([\w\-\.]+\.pdf)", query, re.IGNORECASE)
        matched = self.match_documents_in_query(query)
        is_comparison = self.is_comparison_query(query)

        if explicit_pdfs and not matched:
            unique_refs = sorted({ref.lower() for ref in explicit_pdfs})
            return {
                "status": "not_found",
                "mode": "explicit_reference",
                "chunks": "",
                "sources": [],
                "documents": [],
                "source_document": None,
                "filename_matched": False,
                "message": (
                    "The referenced PDF(s) were not found in the index: "
                    + ", ".join(unique_refs)
                ),
                "retrieval_debug": self._build_retrieval_debug(
                    [],
                    [],
                    available,
                ),
            }

        if is_comparison and explicit_pdfs:
            unique_refs = {ref.lower() for ref in explicit_pdfs}
            matched_names = {item["filename"].lower() for item in matched}
            if len(matched) < len(unique_refs):
                missing = sorted(
                    ref for ref in unique_refs if ref not in matched_names
                )
                return {
                    "status": "not_found",
                    "mode": "comparison",
                    "chunks": "",
                    "sources": [],
                    "documents": [],
                    "source_document": None,
                    "filename_matched": False,
                    "message": (
                        "Comparison requires all referenced PDFs to be indexed. "
                        f"Missing: {', '.join(missing)}"
                    ),
                    "retrieval_debug": self._build_retrieval_debug(
                        [item["filename"] for item in matched],
                        [],
                        [
                            name
                            for name in available
                            if name.lower() not in matched_names
                        ],
                    ),
                }

        if is_comparison and len(matched) < 2 and available:
            query_lower = query.lower().strip()
            if (
                "compare documents" in query_lower
                or "compare pdfs" in query_lower
                or "compare all" in query_lower
            ):
                matched = [
                    {
                        "filename": filename,
                        "source": self._source_path_for_filename(filename),
                        "score": 1.0,
                    }
                    for filename in available
                ]

        matched_filenames = [item["filename"] for item in matched]
        excluded = [name for name in available if name not in matched_filenames]

        if is_comparison and len(matched) >= 2:
            chunks, retrieved_names, documents = self._retrieve_scoped_documents(
                query,
                matched,
                top_k=top_k,
            )
            debug = self._build_retrieval_debug(
                matched_filenames,
                retrieved_names,
                excluded,
            )
            return {
                "status": "ok",
                "mode": "comparison",
                "chunks": chunks,
                "sources": retrieved_names,
                "documents": documents,
                "source_document": None,
                "filename_matched": True,
                "message": "",
                "retrieval_debug": debug,
            }

        if len(matched) == 1:
            match = matched[0]
            documents = self.hybrid_retrieve(
                query,
                top_k=top_k,
                source_filter=match["source"],
            )
            chunks = self._format_retrieved_context(documents)
            retrieved_names = [match["filename"]]
            debug = self._build_retrieval_debug(
                matched_filenames,
                retrieved_names,
                excluded,
            )
            return {
                "status": "ok",
                "mode": "single_document",
                "chunks": chunks,
                "sources": retrieved_names,
                "documents": documents,
                "source_document": match["filename"],
                "filename_matched": True,
                "message": "",
                "retrieval_debug": debug,
            }

        if len(matched) > 1:
            chunks, retrieved_names, documents = self._retrieve_scoped_documents(
                query,
                matched,
                top_k=top_k,
            )
            debug = self._build_retrieval_debug(
                matched_filenames,
                retrieved_names,
                excluded,
            )
            return {
                "status": "ok",
                "mode": "multi_document",
                "chunks": chunks,
                "sources": retrieved_names,
                "documents": documents,
                "source_document": None,
                "filename_matched": True,
                "message": "",
                "retrieval_debug": debug,
            }

        documents = self.hybrid_retrieve(query, top_k=top_k)
        chunks = self._format_retrieved_context(documents)
        sources = self._extract_source_names(documents)
        if not sources:
            sources = ["internal_documents"]

        debug = self._build_retrieval_debug([], sources, available)
        return {
            "status": "ok",
            "mode": "semantic",
            "chunks": chunks,
            "sources": sources,
            "documents": documents,
            "source_document": sources[0] if len(sources) == 1 else None,
            "filename_matched": False,
            "message": "",
            "retrieval_debug": debug,
        }

    def search_documents(self, query: str) -> str:
        """Retrieve top document chunks as combined text."""
        return self.retrieve_for_query(query)["chunks"]

    def retrieve_document_excerpts(
        self,
        source: str,
        topic: str,
        chunks_per_doc: int = FINAL_TOP_K,
    ) -> str:
        """Retrieve representative excerpts from a single indexed document."""
        documents = self.hybrid_retrieve(
            topic,
            top_k=chunks_per_doc,
            source_filter=source,
        )
        if documents:
            return self._format_retrieved_context(documents)

        collection = self.get_store()._collection
        data = collection.get(
            where={"source": source},
            include=["documents", "metadatas"],
        )
        contents = data.get("documents") or []
        metadatas = data.get("metadatas") or []
        fallback_docs = []
        for content, metadata in zip(contents[:chunks_per_doc], metadatas[:chunks_per_doc]):
            fallback_docs.append(
                Document(page_content=content, metadata=metadata or {"source": source})
            )
        return self._format_retrieved_context(fallback_docs)

    def retrieve_all_document_excerpts(
        self,
        topic: str,
        chunks_per_doc: int = FINAL_TOP_K,
    ) -> tuple[str, list[str]]:
        """Retrieve hybrid-ranked excerpts from every indexed PDF."""
        sources = self.get_indexed_sources()
        if not sources:
            return "", []

        sections = []
        document_names = []

        for source in sources:
            document_name = os.path.basename(str(source))
            document_names.append(document_name)
            excerpt = self.retrieve_document_excerpts(
                source,
                topic,
                chunks_per_doc,
            )
            if excerpt.strip():
                sections.append(f"### Document: {document_name}\n\n{excerpt}")

        return "\n\n".join(sections), document_names

    def retrieve_for_report(
        self,
        query: str,
        chunks_per_doc: int = REPORT_CHUNKS_PER_DOC,
        document_wide: bool = False,
    ) -> dict:
        """
        Retrieve expanded per-document context for long-form report generation.
        """
        available = self.get_available_documents()
        if not available:
            return {
                "chunks": "",
                "sources": [],
                "documents": [],
                "document_count": 0,
                "multi_document": False,
            }

        matched = self.match_documents_in_query(query)

        if len(matched) >= 1:
            chunks, retrieved_names, documents = self._retrieve_scoped_documents(
                query,
                matched,
                top_k=chunks_per_doc,
            )
            return {
                "chunks": chunks,
                "sources": retrieved_names,
                "documents": documents,
                "document_count": len(retrieved_names),
                "multi_document": len(retrieved_names) > 1,
            }

        if document_wide or self.is_comparison_query(query):
            chunks, document_names = self.retrieve_all_document_excerpts(
                query,
                chunks_per_doc=chunks_per_doc,
            )
            return {
                "chunks": chunks,
                "sources": document_names,
                "documents": [],
                "document_count": len(document_names),
                "multi_document": len(document_names) > 1,
            }

        documents = self.hybrid_retrieve(
            query,
            top_k=max(chunks_per_doc, FINAL_TOP_K * 2),
        )
        chunks = self._format_retrieved_context(documents)
        sources = self._extract_source_names(documents)
        return {
            "chunks": chunks,
            "sources": sources,
            "documents": documents,
            "document_count": len(sources),
            "multi_document": len(sources) > 1,
        }

    def get_vector_tool(self) -> Tool:
        """Return the shared LangChain vector retrieval tool."""
        if self._vector_tool is None:
            self._vector_tool = Tool(
                name="VectorDatabaseSearch",
                description="Searches internal PDFs and research documents.",
                func=self.search_documents,
            )
        return self._vector_tool


chroma_manager = ChromaManager.get_instance()


def get_available_documents() -> list[str]:
    """Return all uploaded PDF filenames indexed in ChromaDB."""
    return chroma_manager.get_available_documents()


def close_vector_connections() -> None:
    """Release the shared ChromaDB client so the vector store can be rebuilt."""
    chroma_manager.close()


def reinitialize_vector_tool() -> None:
    """Clear cached vector tool after rebuild; Chroma opens on next retrieval."""
    chroma_manager.reinitialize()


def create_tavily_web_search_tool():
    """Returns a TavilySearchResults tool using the Tavily API key."""
    return TavilySearchResults(api_key=TAVILY_API_KEY)


def get_vector_tool() -> Tool:
    """
    Return the shared vector retrieval tool.

    The underlying Chroma connection is not opened until the tool is first run
    or another ChromaManager retrieval method is called.
    """
    return chroma_manager.get_vector_tool()


def create_vector_retrieval_tool():
    """Backward-compatible alias for get_vector_tool()."""
    return get_vector_tool()


__all__ = [
    "ChromaManager",
    "chroma_manager",
    "close_vector_connections",
    "create_tavily_web_search_tool",
    "create_vector_retrieval_tool",
    "get_available_documents",
    "get_vector_tool",
    "reinitialize_vector_tool",
]
