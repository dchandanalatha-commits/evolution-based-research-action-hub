import os
from dotenv import load_dotenv
from openai import OpenAI

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

from sentence_transformers import CrossEncoder
from rank_bm25 import BM25Okapi

# Load environment variables
load_dotenv()

# OpenRouter API setup
client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)

# Load embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load reranker model
reranker = CrossEncoder(
    'cross-encoder/ms-marco-MiniLM-L-6-v2'
)

# Load vector database
db = Chroma(
    persist_directory="vectordb",
    embedding_function=embedding_model
)

# Load documents for BM25
all_docs = db.similarity_search("", k=100)

# Create BM25 corpus
corpus = [doc.page_content.split() for doc in all_docs]

# Initialize BM25
bm25 = BM25Okapi(corpus)

print("Hybrid RAG Chatbot Ready!")
print("Type 'exit' to quit.\n")

while True:

    query = input("Ask a question: ")

    if query.lower() == "exit":
        break

    # VECTOR SEARCH
    vector_results = db.similarity_search(query, k=10)

    # BM25 SEARCH
    tokenized_query = query.split()

    bm25_scores = bm25.get_scores(tokenized_query)

    # Get top BM25 results
    bm25_top_indices = sorted(
        range(len(bm25_scores)),
        key=lambda i: bm25_scores[i],
        reverse=True
    )[:10]

    bm25_results = [all_docs[i] for i in bm25_top_indices]

    # COMBINE RESULTS
    combined_results = vector_results + bm25_results

    # Remove duplicates
    unique_docs = []
    seen = set()

    for doc in combined_results:

        content = doc.page_content

        if content not in seen:
            seen.add(content)
            unique_docs.append(doc)

    # RE-RANKING
    pairs = [
        [query, doc.page_content]
        for doc in unique_docs
    ]

    scores = reranker.predict(pairs)

    scored_results = list(zip(scores, unique_docs))

    scored_results.sort(
        key=lambda x: x[0],
        reverse=True
    )

    # Final top 3 chunks
    results = [
        doc for score, doc
        in scored_results[:3]
    ]

    # Build context
    context = "\n\n".join(
        [doc.page_content for doc in results]
    )

    # Prompt
    prompt = f"""
Use the following context to answer the question.

Context:
{context}

Question:
{query}

Answer clearly and concisely.
"""

    # Generate answer
    response = client.chat.completions.create(
        model="openai/gpt-3.5-turbo",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    answer = response.choices[0].message.content

    # Print answer
    print("\nAnswer:\n")
    print(answer)

    # Print sources
    print("\nSources Used:\n")

    for i, doc in enumerate(results, 1):

        print(f"Source {i}:")
        print(doc.metadata)
        print("-" * 40)

    print("\n" + "=" * 60 + "\n")