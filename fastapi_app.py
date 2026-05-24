"""
FastAPI web application for the Agentic RAG Chatbot
"""
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import asyncio
import uuid
import os
from main import AgenticRAGChatbot


# Pydantic models
class QueryRequest(BaseModel):
    query: str
    session_id: Optional[str] = None
    top_k: Optional[int] = 5
    collections: Optional[List[str]] = None


class QueryResponse(BaseModel):
    status: str
    query: str
    response: str
    sources: List[Dict[str, Any]]
    session_id: str
    trace_id: Optional[str] = None
    error: Optional[str] = None


class DocumentUploadResponse(BaseModel):
    status: str
    file_name: str
    message: str
    trace_id: Optional[str] = None
    error: Optional[str] = None


# FastAPI app
app = FastAPI(
    title="Agentic RAG Chatbot API",
    description="Multi-Format Document QA with Model Context Protocol (MCP)",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global chatbot instance
chatbot = AgenticRAGChatbot()
chatbot_initialized = False


@app.on_event("startup")
async def startup_event():
    """Initialize chatbot on startup"""
    global chatbot_initialized
    try:
        await chatbot.initialize()
        chatbot_initialized = True
        print("✅ Agentic RAG Chatbot initialized successfully!")
    except Exception as e:
        print(f"❌ Failed to initialize chatbot: {str(e)}")


@app.get("/", response_class=HTMLResponse)
async def read_root():
    """Serve the main HTML page"""
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Agentic RAG Chatbot</title>
        <style>
            body {
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                max-width: 1200px;
                margin: 0 auto;
                padding: 20px;
                background-color: #f5f5f5;
            }
            .header {
                text-align: center;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 2rem;
                border-radius: 10px;
                margin-bottom: 2rem;
            }
            .container {
                display: grid;
                grid-template-columns: 1fr 2fr;
                gap: 20px;
            }
            .sidebar {
                background: white;
                padding: 20px;
                border-radius: 10px;
                box-shadow: 0 2px 10px rgba(0,0,0,0.1);
                height: fit-content;
            }
            .chat-container {
                background: white;
                border-radius: 10px;
                box-shadow: 0 2px 10px rgba(0,0,0,0.1);
                display: flex;
                flex-direction: column;
                height: 600px;
            }
            .chat-messages {
                flex: 1;
                padding: 20px;
                overflow-y: auto;
                border-bottom: 1px solid #eee;
            }
            .message {
                margin: 10px 0;
                padding: 10px;
                border-radius: 8px;
            }
            .user-message {
                background: #e3f2fd;
                border-left: 4px solid #2196f3;
            }
            .bot-message {
                background: #f1f8e9;
                border-left: 4px solid #4caf50;
            }
            .chat-input {
                padding: 20px;
                display: flex;
                gap: 10px;
            }
            .chat-input input {
                flex: 1;
                padding: 10px;
                border: 1px solid #ddd;
                border-radius: 5px;
            }
            .btn {
                padding: 10px 20px;
                border: none;
                border-radius: 5px;
                cursor: pointer;
                font-weight: bold;
            }
            .btn-primary {
                background: #2196f3;
                color: white;
            }
            .btn-success {
                background: #4caf50;
                color: white;
            }
            .file-upload {
                margin: 10px 0;
            }
            .file-upload input {
                width: 100%;
                padding: 8px;
                border: 1px solid #ddd;
                border-radius: 5px;
            }
            .sources {
                background: #fff3e0;
                border: 1px solid #ff9800;
                border-radius: 5px;
                padding: 8px;
                margin: 5px 0;
                font-size: 0.9em;
            }
            .loading {
                color: #666;
                font-style: italic;
            }
        </style>
    </head>
    <body>
        <div class="header">
            <h1>🤖 Agentic RAG Chatbot</h1>
            <p>Multi-Format Document QA with Model Context Protocol (MCP)</p>
        </div>
        
        <div class="container">
            <div class="sidebar">
                <h3>📄 Document Upload</h3>
                <div class="file-upload">
                    <input type="file" id="fileInput" accept=".pdf,.docx,.pptx,.csv,.txt,.md">
                    <button class="btn btn-success" onclick="uploadFile()">📤 Upload</button>
                </div>
                
                <h3>📋 Uploaded Documents</h3>
                <div id="uploadedDocs"></div>
                
                <h3>⚙️ Settings</h3>
                <div>
                    <label>OpenAI API Key (Optional):</label>
                    <input type="password" id="apiKey" placeholder="sk-...">
                    <button class="btn btn-primary" onclick="setApiKey()">Set Key</button>
                </div>
                
                <div style="margin-top: 10px;">
                    <label>Top K Results:</label>
                    <input type="number" id="topK" value="5" min="1" max="10" style="width: 60px;">
                </div>
                
                <button class="btn btn-primary" onclick="newSession()" style="margin-top: 10px;">🔄 New Session</button>
            </div>
            
            <div class="chat-container">
                <div class="chat-messages" id="chatMessages">
                    <div class="message bot-message">
                        <strong>🤖 Assistant:</strong> Hello! I'm your Agentic RAG Chatbot. Upload some documents and ask me questions about them!
                    </div>
                </div>
                <div class="chat-input">
                    <input type="text" id="queryInput" placeholder="Ask a question about your documents..." onkeypress="handleKeyPress(event)">
                    <button class="btn btn-primary" onclick="sendQuery()">Send</button>
                </div>
            </div>
        </div>

        <script>
            let sessionId = generateUUID();
            let uploadedDocs = [];

            function generateUUID() {
                return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, function(c) {
                    var r = Math.random() * 16 | 0, v = c == 'x' ? r : (r & 0x3 | 0x8);
                    return v.toString(16);
                });
            }

            function handleKeyPress(event) {
                if (event.key === 'Enter') {
                    sendQuery();
                }
            }

            async function uploadFile() {
                const fileInput = document.getElementById('fileInput');
                const file = fileInput.files[0];
                
                if (!file) {
                    alert('Please select a file');
                    return;
                }

                const formData = new FormData();
                formData.append('file', file);

                try {
                    addMessage('system', `📤 Uploading ${file.name}...`);
                    
                    const response = await fetch('/upload', {
                        method: 'POST',
                        body: formData
                    });
                    
                    const result = await response.json();
                    
                    if (result.status === 'processing') {
                        addMessage('system', `✅ ${file.name} uploaded successfully!`);
                        uploadedDocs.push(file.name);
                        updateUploadedDocs();
                        fileInput.value = '';
                    } else {
                        addMessage('system', `❌ Upload failed: ${result.error}`);
                    }
                } catch (error) {
                    addMessage('system', `❌ Upload error: ${error.message}`);
                }
            }

            async function sendQuery() {
                const queryInput = document.getElementById('queryInput');
                const query = queryInput.value.trim();
                const topK = parseInt(document.getElementById('topK').value);
                
                if (!query) return;

                addMessage('user', query);
                queryInput.value = '';
                
                const thinkingId = addMessage('bot', '🤔 Thinking...');

                try {
                    const response = await fetch('/query', {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json',
                        },
                        body: JSON.stringify({
                            query: query,
                            session_id: sessionId,
                            top_k: topK
                        })
                    });
                    
                    const result = await response.json();
                    
                    // Remove thinking message
                    document.getElementById(thinkingId).remove();
                    
                    if (result.status === 'success') {
                        addMessage('bot', result.response);
                        if (result.sources && result.sources.length > 0) {
                            const sources = result.sources.map(s => s.file_name).join(', ');
                            addMessage('sources', `📚 Sources: ${sources}`);
                        }
                    } else {
                        addMessage('bot', `❌ Error: ${result.error || 'Unknown error'}`);
                    }
                } catch (error) {
                    document.getElementById(thinkingId).remove();
                    addMessage('bot', `❌ Error: ${error.message}`);
                }
            }

            function addMessage(type, content) {
                const chatMessages = document.getElementById('chatMessages');
                const messageId = generateUUID();
                const messageDiv = document.createElement('div');
                messageDiv.id = messageId;
                messageDiv.className = `message ${type === 'user' ? 'user-message' : type === 'sources' ? 'sources' : 'bot-message'}`;
                
                if (type === 'user') {
                    messageDiv.innerHTML = `<strong>👤 You:</strong> ${content}`;
                } else if (type === 'sources') {
                    messageDiv.innerHTML = content;
                } else if (type === 'system') {
                    messageDiv.innerHTML = `<strong>ℹ️ System:</strong> ${content}`;
                } else {
                    messageDiv.innerHTML = `<strong>🤖 Assistant:</strong> ${content}`;
                }
                
                chatMessages.appendChild(messageDiv);
                chatMessages.scrollTop = chatMessages.scrollHeight;
                return messageId;
            }

            function updateUploadedDocs() {
                const docsDiv = document.getElementById('uploadedDocs');
                docsDiv.innerHTML = uploadedDocs.map(doc => `<div>📄 ${doc}</div>`).join('');
            }

            async function setApiKey() {
                const apiKey = document.getElementById('apiKey').value;
                if (!apiKey) return;

                try {
                    const response = await fetch('/set-api-key', {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json',
                        },
                        body: JSON.stringify({ api_key: apiKey })
                    });
                    
                    const result = await response.json();
                    addMessage('system', result.message);
                } catch (error) {
                    addMessage('system', `❌ Error setting API key: ${error.message}`);
                }
            }

            function newSession() {
                sessionId = generateUUID();
                document.getElementById('chatMessages').innerHTML = `
                    <div class="message bot-message">
                        <strong>🤖 Assistant:</strong> New session started! Ask me questions about your documents.
                    </div>
                `;
            }

            // Load uploaded documents on page load
            window.onload = async function() {
                try {
                    const response = await fetch('/documents');
                    const docs = await response.json();
                    uploadedDocs = docs.map(doc => doc.file_name);
                    updateUploadedDocs();
                } catch (error) {
                    console.error('Error loading documents:', error);
                }
            };
        </script>
    </body>
    </html>
    """


@app.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """Upload and process a document"""
    if not chatbot_initialized:
        raise HTTPException(status_code=503, detail="Chatbot not initialized")
    
    try:
        file_content = await file.read()
        result = await chatbot.upload_document(
            file_content=file_content,
            file_name=file.filename
        )
        
        return DocumentUploadResponse(
            status=result.get('status', 'error'),
            file_name=file.filename,
            message=result.get('message', 'Upload completed'),
            trace_id=result.get('trace_id'),
            error=result.get('error')
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """Query documents and get response"""
    if not chatbot_initialized:
        raise HTTPException(status_code=503, detail="Chatbot not initialized")
    
    try:
        result = await chatbot.ask_question(
            query=request.query,
            session_id=request.session_id,
            collections=request.collections,
            top_k=request.top_k
        )
        
        if result.get('status') == 'success':
            return QueryResponse(
                status='success',
                query=result['query'],
                response=result['response'],
                sources=result.get('sources', []),
                session_id=result['session_id'],
                trace_id=result.get('trace_id')
            )
        else:
            return QueryResponse(
                status='error',
                query=request.query,
                response='',
                sources=[],
                session_id=request.session_id or str(uuid.uuid4()),
                error=result.get('error', 'Unknown error')
            )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/documents")
async def get_documents():
    """Get list of uploaded documents"""
    if not chatbot_initialized:
        return []
    
    return chatbot.get_uploaded_documents()


@app.post("/set-api-key")
async def set_api_key(request: dict):
    """Set OpenAI API key"""
    api_key = request.get('api_key')
    if not api_key:
        raise HTTPException(status_code=400, detail="API key required")
    
    chatbot.set_openai_api_key(api_key)
    return {"message": "✅ API key updated successfully"}


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy" if chatbot_initialized else "initializing",
        "agents": ["IngestionAgent", "RetrievalAgent", "LLMResponseAgent", "CoordinatorAgent"]
    }


@app.get("/session/{session_id}/history")
async def get_session_history(session_id: str):
    """Get conversation history for a session"""
    if not chatbot_initialized:
        return []
    
    return chatbot.get_conversation_history(session_id)


@app.get("/trace/{trace_id}")
async def get_message_trace(trace_id: str):
    """Get MCP message trace for debugging"""
    if not chatbot_initialized:
        return []
    
    return chatbot.get_message_trace(trace_id)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
