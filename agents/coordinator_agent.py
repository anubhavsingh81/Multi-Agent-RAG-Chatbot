"""
CoordinatorAgent: Orchestrates the entire RAG pipeline and manages agent communication
FIXED VERSION - Better session and async handling
"""
import asyncio
from typing import Dict, Any, List, Optional
from agents.base_agent import BaseAgent
from mcp.protocol import MCPMessage, MessageType
import uuid


class CoordinatorAgent(BaseAgent):
    """Agent responsible for coordinating the entire RAG pipeline"""
    
    def __init__(self, name: str = "CoordinatorAgent"):
        super().__init__(name)
        self.active_sessions = {}  # Track ongoing conversations
        self.document_collections = {}  # Track uploaded documents
        self.pending_queries = {}  # Track pending queries by trace_id
        self.log("CoordinatorAgent initialized")
    
    async def handle_message(self, message: MCPMessage) -> Optional[MCPMessage]:
        """Handle incoming messages and coordinate responses"""
        if message.type == MessageType.RETRIEVAL_RESPONSE:
            return await self._handle_retrieval_response(message)
        elif message.type == MessageType.LLM_RESPONSE:
            return await self._handle_llm_response(message)
        elif message.type == MessageType.ERROR:
            return await self._handle_error_response(message)
        return None
    
    async def process_document_upload(self, file_path: str = None, file_content: bytes = None, 
                                    file_name: str = "unknown") -> Dict[str, Any]:
        """Process document upload through the RAG pipeline"""
        trace_id = str(uuid.uuid4())
        
        try:
            self.log(f"Starting document upload process for: {file_name}")
            
            # Step 1: Send to IngestionAgent
            ingestion_payload = {
                'file_path': file_path,
                'file_content': file_content,
                'file_name': file_name
            }
            
            self.log(f"Sending ingestion request for {file_name} with trace_id: {trace_id}")
            
            await self.send_message(
                receiver="IngestionAgent",
                msg_type=MessageType.INGESTION_REQUEST,
                payload=ingestion_payload,
                trace_id=trace_id
            )
            
            # Wait for processing to complete
            await asyncio.sleep(3)  # Give time for ingestion and storage
            
            self.log(f"Document upload process completed for: {file_name}")
            
            return {
                'status': 'completed',
                'trace_id': trace_id,
                'file_name': file_name,
                'message': 'Document upload completed successfully'
            }
            
        except Exception as e:
            self.log(f"Error in document upload process: {str(e)}", "ERROR")
            return {
                'status': 'error',
                'error': str(e),
                'file_name': file_name
            }
    
    async def process_query(self, query: str, session_id: str = None, 
                          collections: List[str] = None, top_k: int = 5) -> Dict[str, Any]:
        """Process user query through the RAG pipeline"""
        trace_id = str(uuid.uuid4())
        
        if session_id is None:
            session_id = str(uuid.uuid4())
        
        try:
            print(f"\n🔍 PIPELINE DEBUG: Starting query processing")
            print(f"   Query: '{query}'")
            print(f"   Session ID: {session_id}")
            print(f"   Trace ID: {trace_id}")
            print(f"   Top K: {top_k}")
            
            self.log(f"Processing query: '{query}' (session: {session_id})")
            
            # Initialize session if new
            if session_id not in self.active_sessions:
                self.active_sessions[session_id] = {
                    'conversation_history': [],
                    'created_at': trace_id
                }
                print(f"   🆕 Created new session: {session_id}")
            
            # Create pending query record BEFORE sending the message
            self.pending_queries[trace_id] = {
                'query': query,
                'session_id': session_id,
                'status': 'processing',
                'created_at': trace_id
            }
            
            # Store query in session as well
            self.active_sessions[session_id]['current_query'] = {
                'query': query,
                'trace_id': trace_id,
                'status': 'processing'
            }
            
            print(f"   📝 Query stored in session {session_id} and pending queries {trace_id}")
            
            # Step 1: Send retrieval request
            print(f"\n🔍 STEP 1: Sending retrieval request")
            retrieval_payload = {
                'query': query,
                'top_k': top_k,
                'collections': collections,
                'session_id': session_id
            }
            print(f"   Payload: {retrieval_payload}")
            
            await self.send_message(
                receiver="RetrievalAgent",
                msg_type=MessageType.RETRIEVAL_REQUEST,
                payload=retrieval_payload,
                trace_id=trace_id
            )
            print(f"   ✅ Retrieval request sent to RetrievalAgent")
            
            return {
                'status': 'processing',
                'trace_id': trace_id,
                'session_id': session_id,
                'query': query,
                'message': 'Query processing initiated'
            }
            
        except Exception as e:
            self.log(f"Error processing query: {str(e)}", "ERROR")
            return {
                'status': 'error',
                'error': str(e),
                'query': query,
                'session_id': session_id
            }
    
    async def _handle_retrieval_response(self, message: MCPMessage) -> Optional[MCPMessage]:
        """Handle response from RetrievalAgent"""
        try:
            print(f"\n🔍 COORDINATOR: Received retrieval response")
            print(f"   Status: {message.payload.get('status')}")
            print(f"   Trace ID: {message.trace_id}")
            
            if message.payload.get('status') == 'success':
                # Check if this is from document upload or query processing
                if 'chunks_stored' in message.payload:
                    # Document upload completion
                    file_name = message.payload.get('file_name')
                    collection_name = message.payload.get('collection_name')
                    
                    self.document_collections[file_name] = collection_name
                    self.log(f"Document upload completed: {file_name} -> {collection_name}")
                    
                else:
                    # Query retrieval completion - forward to LLMResponseAgent
                    query = message.payload.get('query')
                    retrieved_chunks = message.payload.get('retrieved_chunks', [])
                    
                    print(f"   Query: '{query}'")
                    print(f"   Chunks received: {len(retrieved_chunks)}")
                    
                    # Get conversation history from the correct session
                    conversation_history = []
                    session_id = None
                    
                    # Find session by trace_id in pending queries
                    if message.trace_id in self.pending_queries:
                        session_id = self.pending_queries[message.trace_id]['session_id']
                        if session_id in self.active_sessions:
                            conversation_history = self.active_sessions[session_id].get('conversation_history', [])
                            print(f"   📝 Found session {session_id} with {len(conversation_history)} history entries")
                    
                    llm_payload = {
                        'query': query,
                        'retrieved_chunks': retrieved_chunks,
                        'conversation_history': conversation_history,
                        'session_id': session_id  # Include session_id for reference
                    }
                    
                    print(f"\n🔍 STEP 2: Sending LLM request")
                    print(f"   Query: '{query}'")
                    print(f"   Chunks: {len(retrieved_chunks)}")
                    print(f"   History entries: {len(conversation_history)}")
                    print(f"   Session ID: {session_id}")
                    
                    await self.send_message(
                        receiver="LLMResponseAgent",
                        msg_type=MessageType.LLM_REQUEST,
                        payload=llm_payload,
                        trace_id=message.trace_id
                    )
                    
                    print(f"   ✅ LLM request sent to LLMResponseAgent")
            
        except Exception as e:
            self.log(f"Error handling retrieval response: {str(e)}", "ERROR")
        
        return None
    
    async def _handle_llm_response(self, message: MCPMessage) -> Optional[MCPMessage]:
        """Handle response from LLMResponseAgent"""
        try:
            query = message.payload.get('query')
            
            print(f"\n🔍 COORDINATOR: Received LLM response")
            print(f"   Status: {message.payload.get('status')}")
            print(f"   Query: '{query}'")
            print(f"   Trace ID: {message.trace_id}")
            
            if message.payload.get('status') == 'success':
                response = message.payload.get('response')
                sources = message.payload.get('sources', [])
                
                self.log(f"LLM response received for query: '{query}'")
                
                # Update both pending queries and session
                session_id = None
                
                # Find and update pending query
                if message.trace_id in self.pending_queries:
                    pending_query = self.pending_queries[message.trace_id]
                    session_id = pending_query['session_id']
                    
                    # Mark as completed in pending queries
                    pending_query.update({
                        'status': 'completed',
                        'response': response,
                        'sources': sources
                    })
                    
                    print(f"   ✅ Updated pending query {message.trace_id} to COMPLETED")
                    print(f"   📝 Session ID from pending: {session_id}")
                
                # Update session if found
                if session_id and session_id in self.active_sessions:
                    session = self.active_sessions[session_id]
                    
                    # Add to conversation history
                    session['conversation_history'].append({
                        'query': query,
                        'response': response,
                        'sources': sources,
                        'timestamp': message.timestamp.isoformat(),
                        'trace_id': message.trace_id
                    })
                    
                    # Update current query status
                    if 'current_query' in session:
                        session['current_query'].update({
                            'status': 'completed',
                            'response': response,
                            'sources': sources
                        })
                    
                    print(f"   ✅ Updated session {session_id} with new conversation entry")
                    print(f"   📝 Total history entries: {len(session['conversation_history'])}")
                    
                    self.log(f"Session {session_id} query marked as completed")
                else:
                    print(f"   ❌ Session {session_id} not found in active sessions!")
                    print(f"   ❌ Active sessions: {list(self.active_sessions.keys())}")
                
                self.log(f"Query processing completed successfully: '{query}'")
            else:
                # Handle error response from LLM agent
                error_msg = message.payload.get('error', 'LLM processing failed')
                self.log(f"LLM error for query '{query}': {error_msg}", "ERROR")
                
                # Mark as error in pending queries
                if message.trace_id in self.pending_queries:
                    self.pending_queries[message.trace_id].update({
                        'status': 'error',
                        'error': error_msg
                    })
                
                # Mark query as error in session
                for session_id, session in self.active_sessions.items():
                    current_query = session.get('current_query', {})
                    if current_query.get('trace_id') == message.trace_id:
                        current_query.update({
                            'status': 'error',
                            'error': error_msg
                        })
                        self.log(f"Session {session_id} query marked as error")
                        break
            
        except Exception as e:
            self.log(f"Error handling LLM response: {str(e)}", "ERROR")
            # Mark query as error on exception
            if message.trace_id in self.pending_queries:
                self.pending_queries[message.trace_id].update({
                    'status': 'error',
                    'error': f"Coordinator error: {str(e)}"
                })
        
        return None
    
    async def _handle_error_response(self, message: MCPMessage) -> Optional[MCPMessage]:
        """Handle error responses from other agents"""
        try:
            error_msg = message.payload.get('error', 'Unknown agent error')
            agent_name = message.sender
            self.log(f"Agent error received from {agent_name}: {error_msg}", "ERROR")
            
            # Update pending query status to error
            if message.trace_id in self.pending_queries:
                self.pending_queries[message.trace_id].update({
                    'status': 'error',
                    'error': f"{agent_name}: {error_msg}"
                })
            
            # Update session status to error
            for session_id, session in self.active_sessions.items():
                current_query = session.get('current_query', {})
                if current_query.get('trace_id') == message.trace_id:
                    current_query.update({
                        'status': 'error',
                        'error': f"{agent_name}: {error_msg}"
                    })
                    self.log(f"Session {session_id} marked as error due to {agent_name} failure")
                    break
            
        except Exception as e:
            self.log(f"Error handling error response: {str(e)}", "ERROR")
        
        return None
    
    def get_query_status(self, trace_id: str) -> Dict[str, Any]:
        """Get status of a specific query by trace_id"""
        if trace_id in self.pending_queries:
            return self.pending_queries[trace_id].copy()
        return {'status': 'not_found', 'trace_id': trace_id}
    
    def get_session_status(self, session_id: str) -> Dict[str, Any]:
        """Get status of a specific session"""
        if session_id in self.active_sessions:
            session = self.active_sessions[session_id]
            return {
                'session_id': session_id,
                'conversation_history': session.get('conversation_history', []),
                'current_query': session.get('current_query', {}),
                'status': 'active'
            }
        return {'status': 'not_found', 'session_id': session_id}
    
    def get_uploaded_documents(self) -> List[Dict[str, str]]:
        """Get list of uploaded documents"""
        return [
            {'file_name': file_name, 'collection': collection}
            for file_name, collection in self.document_collections.items()
        ]
    
    def get_trace_history(self, trace_id: str) -> List[MCPMessage]:
        """Get message history for a specific trace"""
        return self.bus.get_message_history(trace_id)