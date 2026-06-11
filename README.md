# Evolution-Based Research & Action Hub

## Overview

Evolution-Based Research & Action Hub is an AI-powered research assistant built using Retrieval-Augmented Generation (RAG), Agentic AI workflows, and Large Language Models.

The system allows users to upload documents, retrieve information from internal knowledge sources, perform live web searches, generate professional research reports, compare multiple documents, and draft emails based on retrieved insights.

---

## Project Architecture

### Phase 1: Foundations with Modular RAG

Features:

* PDF Document Ingestion
* Text Chunking
* Vector Embeddings
* ChromaDB Vector Store
* Semantic Search

Technologies:

* LangChain
* ChromaDB
* HuggingFace Embeddings
* PyPDFLoader

---

### Phase 2: Agentic Workflows

Features:

* Tool Calling
* Intelligent Query Routing
* Internal Document Search
* Live Web Search Integration

Technologies:

* LangGraph
* Tavily Search
* OpenRouter

---

### Phase 3: Full AI Agent

Features:

* Streamlit Chat Interface
* PDF Upload & Processing
* Multi-Document Retrieval
* Cross-Document Analysis
* Long-Form Report Generation
* Email Drafting
* Session-Based Context Management

Technologies:

* Streamlit
* LangGraph
* ChromaDB
* OpenRouter
* Tavily

---

## Key Capabilities

* Upload and analyze PDFs
* Query internal documents
* Compare multiple PDFs
* Retrieve current web information
* Generate academic research reports
* Generate executive reports
* Draft professional emails
* Multi-tool AI reasoning workflow

---

## Folder Structure

```text
phase1/
│── app.py
│── ingest.py
│── data/

phase2/
│── agent.py
│── tools.py

phase3/
│── graph.py
│── nodes.py
│── tools.py
│── phase3_app.py
```

---

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd evolution-based-research-action-hub
```

Create virtual environment:

```bash
python -m venv venv
```

Activate:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file:

```env
OPENROUTER_API_KEY=your_key
TAVILY_API_KEY=your_key
```

---

## Running the Application

### Phase 1

```bash
streamlit run phase1/app.py
```

### Phase 2

```bash
streamlit run phase2/agentic_ai_app.py
```

### Phase 3

```bash
streamlit run phase3/phase3_app.py
```

---

## Learning Outcomes

* Retrieval-Augmented Generation (RAG)
* Vector Databases
* Agentic AI Workflows
* Tool Calling
* LangGraph State Management
* Document Intelligence
* Multi-Agent Reasoning
* AI Report Generation
* Streamlit Application Development

---

## Author

Chandanalatha Dhanalakota

B.Tech Computer Science Engineering 

GITAM University
