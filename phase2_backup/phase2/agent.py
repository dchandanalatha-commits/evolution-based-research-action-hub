import os
from dotenv import load_dotenv
from openai import OpenAI

from tools import (
    create_tavily_web_search_tool,
    create_vector_retrieval_tool
)

# -----------------------------------
# Load environment variables
# -----------------------------------

load_dotenv()

# -----------------------------------
# OpenRouter Client
# -----------------------------------

client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)

# -----------------------------------
# Load Tools
# -----------------------------------

web_tool = create_tavily_web_search_tool()
vector_tool = create_vector_retrieval_tool()

print("\nPhase 2 Agent Ready!")
print("Type 'exit' to quit.\n")

# -----------------------------------
# Main Agent Loop
# -----------------------------------

while True:

    query = input("Ask a question: ")

    if query.lower() == "exit":
        print("Goodbye!")
        break

    query_lower = query.lower()

    # -----------------------------------
    # Tool Selection Logic
    # -----------------------------------

    use_web = False
    use_vector = False

    # Internal document questions
    if any(word in query_lower for word in [
        "document",
        "docs",
        "pdf",
        "paper",
        "research"
    ]):

        use_vector = True

    # Latest/current questions
    elif any(word in query_lower for word in [
        "latest",
        "current",
        "today",
        "news",
        "2026",
        "trend"
    ]):

        use_web = True

    # Otherwise use both
    else:

        use_web = True
        use_vector = True

    # -----------------------------------
    # Retrieve Context
    # -----------------------------------

    context = ""

    # VECTOR DATABASE
    if use_vector:

        print("\n[Using Vector Database Tool]\n")

        try:

            vector_results = vector_tool.run(query)

            context += f"""
Internal Document Results:
{vector_results}
"""

        except Exception as e:

            print("Vector Tool Error:")
            print(e)

    # WEB SEARCH
    if use_web:

        print("\n[Using Web Search Tool]\n")

        try:

            web_results = web_tool.run(query)

            context += f"""
Web Search Results:
{web_results}
"""

        except Exception as e:

            print("Web Tool Error:")
            print(e)

    # -----------------------------------
    # Final Prompt
    # -----------------------------------

    prompt = f"""
You are an intelligent AI research assistant.

Instructions:
- Answer ONLY using the provided context.
- Do not make up information.
- If user asks for bullet points, use bullet points.
- Keep answers clear and structured.
- If context is insufficient, say so.

Context:
{context}

User Question:
{query}

Answer:
"""

    # -----------------------------------
    # Generate Final Answer
    # -----------------------------------

    try:

        print("\nGenerating final answer...\n")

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

        print("\nFinal Answer:\n")
        print(answer)

    except Exception as e:

        print("\nLLM ERROR:\n")
        print(e)

    print("\n" + "=" * 60 + "\n")