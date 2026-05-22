"""
Streamlit UI for the Agentic RAG Chatbot
FIXED VERSION - Better response handling and debugging
"""
import streamlit as st
import asyncio
import os
import uuid
from typing import Dict, Any, List
from main import AgenticRAGChatbot
import pandas as pd
from datetime import datetime


# Page configuration
st.set_page_config(
    page_title="Agentic RAG Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .user-message {
        background-color: #e3f2fd;
        border-left: 4px solid #2196f3;
    }
    .bot-message {
        background-color: #f1f8e9;
        border-left: 4px solid #4caf50;
    }
    .source-info {
        background-color: #fff3e0;
        border: 1px solid #ff9800;
        border-radius: 0.25rem;
        padding: 0.5rem;
        margin: 0.5rem 0;
        font-size: 0.9rem;
    }
    .debug-info {
        background-color: #f5f5f5;
        border: 1px solid #ddd;
        border-radius: 0.25rem;
        padding: 0.5rem;
        font-family: monospace;
        font-size: 0.8rem;
        margin: 0.5rem 0;
    }
    .status-processing {
        color: #ff9800;
        font-weight: bold;
    }
    .status-success {
        color: #4caf50;
        font-weight: bold;
    }
    .status-error {
        color: #f44336;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_chatbot():
    """Initialize and cache the chatbot instance"""
    return AgenticRAGChatbot()


async def initialize_chatbot(chatbot, gemini_key=None, openai_key=None):
    """Initialize chatbot with optional API keys"""
    if gemini_key:
        chatbot.set_gemini_api_key(gemini_key)
    if openai_key:
        chatbot.set_openai_api_key(openai_key)
    await chatbot.initialize()


def main():
    # Header
    st.markdown('<h1 class="main-header">🤖 Agentic RAG Chatbot</h1>', unsafe_allow_html=True)
    st.markdown("**Multi-Format Document QA with Model Context Protocol (MCP)**")
    
    # Initialize session state
    if 'chatbot' not in st.session_state:
        st.session_state.chatbot = get_chatbot()
        st.session_state.initialized = False
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.conversation_history = []
        st.session_state.uploaded_docs = []
        st.session_state.debug_mode = False
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Debug mode toggle
        st.session_state.debug_mode = st.checkbox("🔍 Debug Mode", value=st.session_state.debug_mode)
        
        # API Configuration
        st.subheader("🔑 API Configuration")
        
        api_provider = st.selectbox(
            "Choose API Provider",
            ["Auto-detect", "Google Gemini (Free)", "OpenAI (Paid)"],
            help="Gemini API is free! Get your key at: https://makersuite.google.com/app/apikey"
        )
        
        gemini_key = None
        openai_key = None
        
        if api_provider == "Google Gemini (Free)" or api_provider == "Auto-detect":
            gemini_key = st.text_input(
                "🤖 Gemini API Key (Free!)",
                type="password",
                help="Get your free Gemini API key at: https://makersuite.google.com/app/apikey"
            )
            
            if gemini_key and gemini_key != st.session_state.get('gemini_key', ''):
                st.session_state.gemini_key = gemini_key
                if st.session_state.initialized:
                    st.session_state.chatbot.set_gemini_api_key(gemini_key)
                st.success("✅ Gemini API key configured!")
        
        if api_provider == "OpenAI (Paid)" or api_provider == "Auto-detect":
            openai_key = st.text_input(
                "🔓 OpenAI API Key (Paid)",
                type="password",
                help="Enter your OpenAI API key. This is a paid service."
            )
            
            if openai_key and openai_key != st.session_state.get('openai_key', ''):
                st.session_state.openai_key = openai_key
                if st.session_state.initialized:
                    st.session_state.chatbot.set_openai_api_key(openai_key)
                st.success("✅ OpenAI API key configured!")
        
        # API Status Display
        if st.session_state.initialized:
            try:
                api_status = st.session_state.chatbot.get_api_status()
                current_provider = api_status.get('current_provider', 'fallback')
                
                if current_provider == 'gemini':
                    st.success(f"🤖 Using: Google Gemini (Free) - {api_status.get('gemini_model', 'gemini-pro')}")
                elif current_provider == 'openai':
                    st.info(f"🔓 Using: OpenAI (Paid) - {api_status.get('openai_model', 'gpt-3.5-turbo')}")
                else:
                    st.warning("⚠️ Using: Fallback responses (No API key configured)")
            except Exception as e:
                if st.session_state.debug_mode:
                    st.error(f"API Status Error: {e}")
        
        # Initialize button
        if st.button("🚀 Initialize Chatbot", type="primary"):
            with st.spinner("Initializing agents..."):
                try:
                    asyncio.run(initialize_chatbot(
                        st.session_state.chatbot, 
                        gemini_key=gemini_key, 
                        openai_key=openai_key
                    ))
                    st.session_state.initialized = True
                    st.success("✅ Chatbot initialized successfully!")
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ Initialization failed: {str(e)}")
                    if st.session_state.debug_mode:
                        st.exception(e)
        
        st.divider()
        
        # Document Upload Section
        st.header("📄 Document Upload")
        
        uploaded_file = st.file_uploader(
            "Upload Document",
            type=['pdf', 'docx', 'pptx', 'csv', 'txt', 'md'],
            help="Supported formats: PDF, DOCX, PPTX, CSV, TXT, MD"
        )
        
        if uploaded_file and st.session_state.initialized:
            if st.button("📤 Upload & Process"):
                upload_container = st.container()
                
                with upload_container:
                    status_placeholder = st.empty()
                    progress_placeholder = st.empty()
                    details_placeholder = st.empty()
                    
                    try:
                        file_content = uploaded_file.read()
                        file_size = len(file_content)
                        
                        # Show upload progress
                        with status_placeholder:
                            st.info("📤 Uploading document...")
                        with progress_placeholder:
                            progress_bar = st.progress(0.25)
                        with details_placeholder:
                            st.write(f"📄 **File:** {uploaded_file.name} ({file_size:,} bytes)")
                        
                        # Process upload
                        result = asyncio.run(
                            st.session_state.chatbot.upload_document(
                                file_content=file_content,
                                file_name=uploaded_file.name
                            )
                        )
                        
                        progress_bar.progress(0.75)
                        
                        # Wait a moment for processing
                        import time
                        time.sleep(1)
                        progress_bar.progress(1.0)
                        
                        if result.get('status') in ['completed', 'processing']:
                            with status_placeholder:
                                st.success("✅ Document uploaded successfully!")
                            
                            with details_placeholder:
                                st.write(f"📄 **File:** {uploaded_file.name}")
                                st.write(f"📊 **Size:** {file_size:,} bytes")
                                st.write(f"🔗 **Trace ID:** {result.get('trace_id', 'N/A')[:8]}...")
                                st.write("✅ **Status:** Ready for queries!")
                            
                            # Add to uploaded docs
                            st.session_state.uploaded_docs.append({
                                'name': uploaded_file.name,
                                'size': file_size,
                                'uploaded_at': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                'trace_id': result.get('trace_id', 'N/A')
                            })
                            
                            st.balloons()
                            
                        else:
                            with status_placeholder:
                                st.error(f"❌ Upload failed: {result.get('error', 'Unknown error')}")
                            if st.session_state.debug_mode:
                                with details_placeholder:
                                    st.json(result)
                    
                    except Exception as e:
                        with status_placeholder:
                            st.error(f"❌ Upload error: {str(e)}")
                        if st.session_state.debug_mode:
                            st.exception(e)
        
        # Show uploaded documents
        if st.session_state.uploaded_docs:
            st.subheader("📋 Uploaded Documents")
            for doc in st.session_state.uploaded_docs:
                with st.expander(f"📄 {doc['name']}", expanded=False):
                    st.write(f"📊 **Size:** {doc['size']:,} bytes")
                    st.write(f"⏰ **Uploaded:** {doc['uploaded_at']}")
                    st.write(f"🔗 **Trace ID:** {doc.get('trace_id', 'N/A')[:8]}...")
        
        st.divider()
        
        # Session Management
        st.header("💬 Session")
        st.write(f"**Session ID:** `{st.session_state.session_id[:8]}...`")
        
        if st.button("🔄 New Session"):
            st.session_state.session_id = str(uuid.uuid4())
            st.session_state.conversation_history = []
            st.rerun()
        
        # Advanced Settings
        with st.expander("🔧 Advanced Settings"):
            top_k = st.slider("Top K Results", min_value=1, max_value=10, value=3)
            show_sources = st.checkbox("Show Sources", value=True)
            show_debug_info = st.checkbox("Show Debug Info", value=st.session_state.debug_mode)
    
    # Main Chat Interface
    if not st.session_state.initialized:
        st.info("👈 Please initialize the chatbot using the sidebar to start chatting.")
        
        # Show system info
        st.subheader("🏗️ System Architecture")
        st.markdown("""
        This Agentic RAG Chatbot uses a multi-agent architecture with Model Context Protocol (MCP):
        
        **🔄 CoordinatorAgent**: Orchestrates the entire pipeline  
        **📝 IngestionAgent**: Parses documents (PDF, DOCX, PPTX, CSV, TXT, MD)  
        **🔍 RetrievalAgent**: Handles embeddings and semantic search  
        **🤖 LLMResponseAgent**: Generates final responses using context
        """)
        
        return
    
    # Chat Interface
    st.subheader("💬 Chat with Your Documents")
    
    # Display conversation history
    for i, turn in enumerate(st.session_state.conversation_history):
        # User message
        st.markdown(f"""
        <div class="chat-message user-message">
            <strong>👤 You:</strong> {turn['query']}
        </div>
        """, unsafe_allow_html=True)
        
        # Bot response
        response_text = turn['response']
        if response_text == "🤔 Processing...":
            st.markdown(f"""
            <div class="chat-message bot-message">
                <strong>🤖 Assistant:</strong> <span class="status-processing">{response_text}</span>
            </div>
            """, unsafe_allow_html=True)
        elif "Error:" in response_text or "Timeout:" in response_text:
            st.markdown(f"""
            <div class="chat-message bot-message">
                <strong>🤖 Assistant:</strong> <span class="status-error">{response_text}</span>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="chat-message bot-message">
                <strong>🤖 Assistant:</strong> {response_text}
            </div>
            """, unsafe_allow_html=True)
        
        # Sources
        if show_sources and turn.get('sources'):
            sources_text = ", ".join([s['file_name'] for s in turn['sources']])
            st.markdown(f"""
            <div class="source-info">
                <strong>📚 Sources:</strong> {sources_text}
            </div>
            """, unsafe_allow_html=True)
        
        # Debug info
        if show_debug_info and turn.get('debug_info'):
            st.markdown(f"""
            <div class="debug-info">
                <strong>🔍 Debug:</strong><br>
                Trace ID: {turn.get('trace_id', 'N/A')}<br>
                Status: {turn.get('debug_info', {}).get('status', 'N/A')}<br>
                Processing Time: {turn.get('debug_info', {}).get('processing_time', 'N/A')}
            </div>
            """, unsafe_allow_html=True)
    
    # Chat input
    query = st.chat_input("Ask a question about your documents...")
    
    if query:
        # Add user message to history immediately with processing status
        st.session_state.conversation_history.append({
            'query': query,
            'response': "🤔 Processing...",
            'sources': [],
            'trace_id': None,
            'debug_info': {'status': 'processing', 'start_time': datetime.now()}
        })
        st.rerun()
    
    # Process the latest query if it's still being processed
    if (st.session_state.conversation_history and 
        st.session_state.conversation_history[-1]['response'] == "🤔 Processing..."):
        
        latest_query = st.session_state.conversation_history[-1]['query']
        start_time = st.session_state.conversation_history[-1]['debug_info']['start_time']
        
        # Show processing status in real-time
        processing_placeholder = st.empty()
        
        with processing_placeholder:
            with st.spinner("🔍 Searching documents and generating response..."):
                try:
                    result = asyncio.run(
                        st.session_state.chatbot.ask_question(
                            query=latest_query,
                            session_id=st.session_state.session_id,
                            top_k=top_k
                        )
                    )
                    
                    # Calculate processing time
                    processing_time = (datetime.now() - start_time).total_seconds()
                    
                    # Debug info
                    if st.session_state.debug_mode:
                        st.write(f"🔍 **Debug Result:** Status = {result.get('status')}")
                        if result.get('status') != 'success':
                            st.json(result)
                    
                    # Update the conversation history
                    if result.get('status') == 'success':
                        st.session_state.conversation_history[-1].update({
                            'response': result['response'],
                            'sources': result.get('sources', []),
                            'trace_id': result.get('trace_id'),
                            'debug_info': {
                                'status': 'completed',
                                'processing_time': f"{processing_time:.1f}s",
                                'chunks_used': len(result.get('sources', []))
                            }
                        })
                    elif result.get('status') == 'timeout':
                        st.session_state.conversation_history[-1].update({
                            'response': f"⏰ Timeout: Query processing took longer than expected. The system may be busy or there might be an issue with the document processing pipeline.",
                            'debug_info': {
                                'status': 'timeout',
                                'processing_time': f"{processing_time:.1f}s"
                            }
                        })
                    elif result.get('status') == 'error':
                        st.session_state.conversation_history[-1].update({
                            'response': f"❌ Error: {result.get('error', 'Unknown error')}",
                            'debug_info': {
                                'status': 'error',
                                'processing_time': f"{processing_time:.1f}s",
                                'error': result.get('error')
                            }
                        })
                    else:
                        st.session_state.conversation_history[-1].update({
                            'response': f"❓ Unexpected response: {result.get('status')} - {result.get('message', 'No message')}",
                            'debug_info': {
                                'status': 'unexpected',
                                'processing_time': f"{processing_time:.1f}s",
                                'full_result': result
                            }
                        })
                    
                except Exception as e:
                    processing_time = (datetime.now() - start_time).total_seconds()
                    st.session_state.conversation_history[-1].update({
                        'response': f"❌ System Error: {str(e)}",
                        'debug_info': {
                            'status': 'system_error',
                            'processing_time': f"{processing_time:.1f}s",
                            'exception': str(e)
                        }
                    })
                    
                    if st.session_state.debug_mode:
                        st.exception(e)
        
        # Clear the processing placeholder and rerun to show the result
        processing_placeholder.empty()
        st.rerun()
    
    # Footer
    st.divider()
    st.markdown("""
    <div style="text-align: center; color: #666; font-size: 0.9rem;">
        🤖 Agentic RAG Chatbot with Model Context Protocol (MCP)<br>
        Built with Streamlit, ChromaDB, and Sentence Transformers
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()