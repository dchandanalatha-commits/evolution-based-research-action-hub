import os
import streamlit as st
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

# -----------------------------------
# Streamlit UI
# -----------------------------------

st.set_page_config(
    page_title="Phase 2 Agentic AI",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Phase 2 Agentic AI System")

st.write("""
This AI agent can:
- Search internal documents
- Search the live web
- Decide which tool to use
""")

# -----------------------------------
# User Input
# -----------------------------------

query = st.text_input("Ask a question:")

# -----------------------------------
# Run Agent
# -----------------------------------

if st.button("Submit"):

    if query:

        query_lower = query.lower()

        use_web = False
        use_vector = False

        # Internal docs
        if any(word in query_lower for word in [
            "document",
            "docs",
            "pdf",
            "paper",
            "research"
        ]):

            use_vector = True

        # Current/live info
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

        context = ""

        # -----------------------------------
        # Vector Tool
        # -----------------------------------

        if use_vector:

            st.subheader("📄 Using Vector Database Tool")

            try:

                vector_results = vector_tool.run(query)

                st.write(vector_results)

                context += f"""
Internal Document Results:
{vector_results}
"""

            except Exception as e:

                st.error(f"Vector Tool Error: {e}")

        # -----------------------------------
        # Web Tool
        # -----------------------------------

        if use_web:

            st.subheader("🌐 Using Web Search Tool")

            try:

                web_results = web_tool.run(query)

                st.write(web_results)

                context += f"""
Web Search Results:
{web_results}
"""

            except Exception as e:

                st.error(f"Web Tool Error: {e}")

        # -----------------------------------
        # Final Prompt
        # -----------------------------------

        prompt = f"""
You are an intelligent AI research assistant.

Instructions:
- Answer ONLY using the provided context.
- Do not hallucinate.
- Use bullet points if requested.
- Keep answers clear and structured.

Context:
{context}

User Question:
{query}

Answer:
"""

        # -----------------------------------
        # Generate Final Answer
        # -----------------------------------

        st.subheader("🤖 Final AI Answer")

        try:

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

            st.success(answer)

        except Exception as e:

            st.error(f"LLM Error: {e}")