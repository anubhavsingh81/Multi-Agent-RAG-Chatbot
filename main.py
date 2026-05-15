"""
Main application that integrates all agents and provides the RAG chatbot functionality
FIXED VERSION - Better session polling and async handling
"""
import asyncio
import os
from typing import Dict, Any, List, Optional
from agents.ingestion_agent import IngestionAgent
from agents.retrieval_agent import RetrievalAgent
from agents.llm_response_agent import LLMResponseAgent
# Import the fixed coordinator
from agents.coordinator_agent import CoordinatorAgent
from mcp.protocol import mcp_bus


class AgenticRAGChatbot:
    """Main RAG chatbot application with agentic architecture"""
    
    def __init__(self, openai_api_key: Optional[str] = None, gemini_api_key: Optional[str] = None):
        self.openai_api_key = openai_api_key
        self.gemini_api_key = gemini_api_key
        self.agents = {}
        self.coordinator = None
        self.is_initialized = False
    
    async def initialize(self):
        """Initialize all agents and the message bus"""
        if self.is_initialized:
            return
        
        print("Initializing Agentic RAG Chatbot...")
        
        # Initialize agents
        self.agents['ingestion'] = IngestionAgent()
        self.agents['retrieval'] = RetrievalAgent()
        self.agents['llm_response'] = LLMResponseAgent(
            openai_api_key=self.openai_api_key,
            gemini_api_key=self.gemini_api_key
        )
        self.coordinator = CoordinatorAgent()
        
        # Give agents a moment to subscribe to the message bus
        await asyncio.sleep(0.1)
        
        self.is_initialized = True
        print("✅ All agents initialized successfully!")
        print("📋 Available agents:", list(self.agents.keys()) + ['coordinator'])
    
    async def upload_document(self, file_path: str = None, file_content: bytes = None, 
                            file_name: str = "unknown") -> Dict[str, Any]:
        """Upload and process a document"""
        if not self.is_initialized:
            await self.initialize()
        
        result = await self.coordinator.process_document_upload(
            file_path=file_path,
            file_content=file_content,
            file_name=file_name
        )
        
        # Wait a bit for processing to complete
        if result.get('status') == 'processing':
            await asyncio.sleep(2)  # Allow time for ingestion and storage
        
        return result
    
    async def ask_question(self, query: str, session_id: str = None, 
                          collections: List[str] = None, top_k: int = 5) -> Dict[str, Any]:
        """Ask a question and get a response with improved polling"""
        if not self.is_initialized:
            await self.initialize()
        
        # Initiate query processing
        result = await self.coordinator.process_query(
            query=query,
            session_id=session_id,
            collections=collections,
            top_k=top_k
        )
        
        if result.get('status') == 'processing':
            trace_id = result.get('trace_id')
            session_id = result.get('session_id')
            
            print(f"\n🔍 MAIN: Starting polling for trace_id: {trace_id}, session_id: {session_id}")
            
            # Poll for completion with shorter intervals but longer total time
            max_attempts = 15  # 15 seconds total
            for attempt in range(max_attempts):
                await asyncio.sleep(1)  # Check every second
                
                print(f"🔄 Polling attempt {attempt+1}/{max_attempts}")
                
                # First check by trace_id (more reliable)
                query_status = self.coordinator.get_query_status(trace_id)
                print(f"   Query status by trace_id: {query_status.get('status')}")
                
                if query_status.get('status') == 'completed':
                    print(f"   ✅ Query completed via trace_id check!")
                    return {
                        'status': 'success',
                        'query': query_status['query'],
                        'response': query_status['response'],
                        'sources': query_status.get('sources', []),
                        'session_id': session_id,
                        'trace_id': trace_id
                    }
                elif query_status.get('status') == 'error':
                    print(f"   ❌ Query failed via trace_id check!")
                    return {
                        'status': 'error',
                        'error': query_status.get('error', 'Unknown error'),
                        'query': query,
                        'session_id': session_id
                    }
                
                # Fallback: check by session
                session_status = self.coordinator.get_session_status(session_id)
                print(f"   Session status: {session_status.get('status')}")
                
                if session_status.get('status') == 'active':
                    current_query = session_status.get('current_query', {})
                    query_state = current_query.get('status')
                    print(f"   Current query status in session: {query_state}")
                    
                    if query_state == 'completed':
                        print(f"   ✅ Query completed via session check!")
                        # Get the latest conversation entry
                        history = session_status.get('conversation_history', [])
                        if history:
                            latest = history[-1]
                            # Verify this is the right conversation turn
                            if latest.get('trace_id') == trace_id or latest.get('query') == query:
                                return {
                                    'status': 'success',
                                    'query': latest['query'],
                                    'response': latest['response'],
                                    'sources': latest['sources'],
                                    'session_id': session_id,
                                    'trace_id': trace_id
                                }
                    elif query_state == 'error':
                        print(f"   ❌ Query failed via session check!")
                        return {
                            'status': 'error',
                            'error': current_query.get('error', 'Unknown error'),
                            'query': query,
                            'session_id': session_id
                        }
                
                # Short delay before next check
                if attempt < max_attempts - 1:  # Don't sleep on the last attempt
                    print(f"   ⏳ Waiting 1 second before next check...")
            
            # Timeout
            print(f"   ⏰ Timeout after {max_attempts} seconds")
            return {
                'status': 'timeout',
                'message': f'Query processing timed out after {max_attempts} seconds',
                'query': query,
                'session_id': session_id,
                'trace_id': trace_id
            }
        
        return result
    
    def get_uploaded_documents(self) -> List[Dict[str, str]]:
        """Get list of uploaded documents"""
        if not self.is_initialized:
            return []
        
        # Get documents from coordinator and also check retrieval agent collections
        coordinator_docs = self.coordinator.get_uploaded_documents()
        
        # Also get collections from retrieval agent
        if 'retrieval' in self.agents:
            collections = self.agents['retrieval'].list_collections()
            for collection_name in collections:
                # Convert collection name back to file name format
                file_name = collection_name.replace('_', ' ').replace('-', ' ').title()
                if not any(doc['file_name'] == file_name for doc in coordinator_docs):
                    coordinator_docs.append({
                        'file_name': file_name,
                        'collection': collection_name
                    })
        
        return coordinator_docs
    
    def get_conversation_history(self, session_id: str) -> List[Dict[str, Any]]:
        """Get conversation history for a session"""
        if not self.is_initialized:
            return []
        
        session_status = self.coordinator.get_session_status(session_id)
        return session_status.get('conversation_history', [])
    
    def get_message_trace(self, trace_id: str) -> List[Dict[str, Any]]:
        """Get MCP message trace for debugging"""
        if not self.is_initialized:
            return []
        
        messages = self.coordinator.get_trace_history(trace_id)
        return [msg.dict() for msg in messages]
    
    def set_openai_api_key(self, api_key: str):
        """Set OpenAI API key"""
        self.openai_api_key = api_key
        if self.is_initialized and 'llm_response' in self.agents:
            self.agents['llm_response'].set_openai_api_key(api_key)
    
    def set_gemini_api_key(self, api_key: str):
        """Set Gemini API key"""
        self.gemini_api_key = api_key
        if self.is_initialized and 'llm_response' in self.agents:
            self.agents['llm_response'].set_gemini_api_key(api_key)
    
    def set_api_key(self, api_key: str, provider: str = "auto"):
        """Set API key with auto-detection or specified provider"""
        if provider == "gemini" or (provider == "auto" and api_key.startswith("AIza")):
            self.set_gemini_api_key(api_key)
        elif provider == "openai" or (provider == "auto" and api_key.startswith("sk-")):
            self.set_openai_api_key(api_key)
        else:
            # Default to OpenAI for backward compatibility
            self.set_openai_api_key(api_key)
    
    def get_api_status(self) -> Dict[str, Any]:
        """Get current API configuration status"""
        if self.is_initialized and 'llm_response' in self.agents:
            return self.agents['llm_response'].get_api_status()
        return {
            "current_provider": "fallback",
            "openai_configured": bool(self.openai_api_key),
            "gemini_configured": bool(self.gemini_api_key),
            "openai_model": "gpt-3.5-turbo",
            "gemini_model": "gemini-pro"
        }


# Example usage and testing
async def main():
    """Example usage of the Agentic RAG Chatbot"""
    # Initialize chatbot
    chatbot = AgenticRAGChatbot()
    await chatbot.initialize()
    
    print("\n🤖 Agentic RAG Chatbot Demo")
    print("=" * 50)
    
    # Example 1: Upload a document
    print("\n📄 Uploading sample document...")
    sample_text = """
    Company Performance Report Q1 2024
    
    Key Performance Indicators (KPIs):
    - Revenue: $2.5M (up 15% from Q4 2023)
    - Customer Acquisition: 1,200 new customers
    - Customer Satisfaction: 4.2/5.0
    - Employee Satisfaction: 87%
    
    Strategic Initiatives:
    - Launched new product line in March
    - Expanded to 3 new markets
    - Implemented AI-driven customer support
    
    Challenges:
    - Supply chain delays affected 12% of orders
    - Increased competition in core markets
    - Need to improve customer retention rate
    """
    
    upload_result = await chatbot.upload_document(
        file_content=sample_text.encode('utf-8'),
        file_name="q1_2024_report.txt"
    )
    print(f"Upload result: {upload_result}")
    
    # Example 2: Ask questions
    questions = [
        "What were the key KPIs in Q1 2024?",
        "What challenges did the company face?",
        "How much revenue was generated?"
    ]
    
    session_id = "demo_session_001"
    
    for question in questions:
        print(f"\n❓ Question: {question}")
        response = await chatbot.ask_question(question, session_id=session_id)
        
        if response.get('status') == 'success':
            print(f"🤖 Response: {response['response']}")
            print(f"📚 Sources: {[s['file_name'] for s in response.get('sources', [])]}")
        else:
            print(f"❌ Error: {response}")
    
    # Show uploaded documents
    print(f"\n📋 Uploaded documents: {chatbot.get_uploaded_documents()}")
    
    # Show conversation history
    print(f"\n💬 Conversation history:")
    history = chatbot.get_conversation_history(session_id)
    for i, turn in enumerate(history, 1):
        print(f"  {i}. Q: {turn['query']}")
        print(f"     A: {turn['response'][:100]}...")


if __name__ == "__main__":
    asyncio.run(main())