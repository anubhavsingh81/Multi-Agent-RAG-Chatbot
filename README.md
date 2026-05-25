# Intelligent Document Assistant: Agentic RAG with MCP
An AI-powered document question-answering system that allows users to upload documents and ask questions using natural language.

Built using a four-agent architecture, RAG, MCP-based communication, semantic search, and LLMs to provide context-aware answers from uploaded documents.

✨ Features
📄 Supports PDF, DOCX, PPTX, CSV, TXT, and MD files.
🤖 Four specialized AI agents.
🔄 MCP-based agent communication.
🔍 Semantic search using vector embeddings.
💬 Multi-turn conversational chat.
📚 Context-aware answers with source references.
🌐 Multiple interfaces: Streamlit, FastAPI, and CLI.
🏗️ Architecture

The system consists of four specialized agents:

Agent	Responsibility
CoordinatorAgent	Manages workflows and agent communication.
IngestionAgent	Extracts and chunks document content.
RetrievalAgent	Generates embeddings and performs semantic search.
LLMResponseAgent	Generates answers using retrieved context.
System Workflow
mermaid
flowchart TD
    A[Document Upload] --> B[Coordinator Agent]
    B --> C[Ingestion Agent]
    C --> D[Text Extraction & Chunking]
    D --> E[Retrieval Agent]
    E --> F[Embeddings]
    F --> G[(ChromaDB)]

    H[User Query] --> B
    B --> E
    E --> I[Semantic Search]
    I --> J[LLM Response Agent]
    J --> K[Context-Aware Answer]
    K --> L[User]

🔄 MCP Communication

Agents exchange structured messages containing sender, receiver, message type, trace ID, timestamp, and payload.

This helps maintain consistent communication, request tracking, and error handling across agents.

🛠️ Tech Stack
Category	Technologies
Language	Python 3.8+
Async Processing	AsyncIO
Validation	Pydantic
Document Processing	PyPDF2, python-docx, python-pptx, Pandas
Embeddings	Sentence Transformers
Vector Database	ChromaDB
LLM	OpenAI API (Optional)
Frontend	Streamlit, HTML, CSS, JavaScript
Backend	FastAPI
🖥️ Interfaces
Streamlit: Document upload, interactive chat, source references, and MCP tracing.
FastAPI: Web-based interface and REST API integration.
CLI: Command-line interaction.
🚧 Challenges & Solutions
Agent Coordination: Structured MCP messaging for communication between agents.
Multiple File Formats: Modular document parsing.
Conversation Management: Session-based state management.
Retrieval Performance: Vector indexing and optimized document chunking.
📊 Performance Metrics
Metric	Reported Performance
Query Response Time	Less than 2 seconds
Document Processing	1,000 pages/minute
Retrieval Relevance	85%+
Memory Usage	Less than 1 GB for 10K documents
Concurrent Users	50+

Performance figures should be validated through reproducible benchmarks.

🔮 Future Enhancements
Multimodal support for images, audio, and video.
User authentication and document access control.
Advanced RAG and multi-step reasoning.
Distributed deployment.
Slack and Microsoft Teams integration.
Multilingual document processing.
🎯 Key Highlights
Four-agent architecture for modular AI processing.
MCP-based structured agent communication.
Multi-format document ingestion.
Semantic search with ChromaDB.
Context-aware conversational question answering.
Multiple application interfaces.

Built with Python, Agentic AI, RAG, MCP, and ChromaDB.