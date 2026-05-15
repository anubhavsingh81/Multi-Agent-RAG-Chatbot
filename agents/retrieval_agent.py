"""
RetrievalAgent: Handles embedding generation and semantic retrieval
"""
import os
from typing import Dict, Any, List, Optional
import chromadb
from sentence_transformers import SentenceTransformer
from agents.base_agent import BaseAgent
from mcp.protocol import MCPMessage, MessageType
import uuid


class RetrievalAgent(BaseAgent):
    """Agent responsible for embedding generation and semantic retrieval"""
    
    def __init__(self, name: str = "RetrievalAgent", embedding_model: str = "all-MiniLM-L6-v2"):
        super().__init__(name)
        self.embedding_model = SentenceTransformer(embedding_model)
        
        # Use persistent storage for ChromaDB
        import tempfile
        import os
        self.persist_directory = os.path.join(tempfile.gettempdir(), "agentic_rag_chroma")
        os.makedirs(self.persist_directory, exist_ok=True)
        
        self.chroma_client = chromadb.PersistentClient(path=self.persist_directory)
        self.collections = {}
        
        # Load existing collections
        self._load_existing_collections()
        
        self.log(f"RetrievalAgent initialized with model: {embedding_model}")
        self.log(f"Using persistent storage at: {self.persist_directory}")
    
    async def handle_message(self, message: MCPMessage) -> Optional[MCPMessage]:
        """Handle incoming messages for retrieval operations"""
        if message.type == MessageType.RETRIEVAL_REQUEST:
            return await self._process_retrieval_request(message)
        elif message.type == MessageType.INGESTION_RESPONSE:
            return await self._process_ingestion_response(message)
        return None
    
    async def _process_ingestion_response(self, message: MCPMessage) -> MCPMessage:
        """Process chunks from IngestionAgent and store in vector DB"""
        try:
            chunks = message.payload.get('chunks', [])
            metadata = message.payload.get('metadata', {})
            file_name = metadata.get('file_name', 'unknown')
            
            self.log(f"Storing {len(chunks)} chunks for {file_name}")
            
            if not chunks:
                self.log(f"WARNING: No chunks received for {file_name}!", "ERROR")
                return
            
            # Create or get collection for this document
            collection_name = self._sanitize_collection_name(file_name)
            self.log(f"Using collection name: {collection_name}")
            collection = self._get_or_create_collection(collection_name)
            
            # Generate embeddings and store chunks
            texts = [chunk['text'] for chunk in chunks]
            embeddings = self.embedding_model.encode(texts).tolist()
            
            # Prepare metadata for each chunk
            chunk_metadata = []
            chunk_ids = []
            
            for i, chunk in enumerate(chunks):
                chunk_metadata.append({
                    'file_name': file_name,
                    'chunk_index': chunk['chunk_index'],
                    'start_pos': chunk['start_pos'],
                    'end_pos': chunk['end_pos'],
                    'file_type': metadata.get('file_type', 'unknown')
                })
                chunk_ids.append(chunk['id'])
            
            # Add to ChromaDB
            collection.add(
                embeddings=embeddings,
                documents=texts,
                metadatas=chunk_metadata,
                ids=chunk_ids
            )
            
            response_payload = {
                'status': 'success',
                'collection_name': collection_name,
                'chunks_stored': len(chunks),
                'file_name': file_name
            }
            
            self.log(f"Successfully stored {len(chunks)} chunks in collection: {collection_name}")
            
            return await self.send_message(
                receiver="CoordinatorAgent",
                msg_type=MessageType.RETRIEVAL_RESPONSE,
                payload=response_payload,
                trace_id=message.trace_id
            )
            
        except Exception as e:
            self.log(f"Error storing chunks: {str(e)}", "ERROR")
            return await self.send_message(
                receiver="CoordinatorAgent",
                msg_type=MessageType.ERROR,
                payload={'error': str(e), 'status': 'failed'},
                trace_id=message.trace_id
            )
    
    async def _process_retrieval_request(self, message: MCPMessage) -> MCPMessage:
        """Process semantic retrieval request"""
        try:
            query = message.payload.get('query', '')
            top_k = message.payload.get('top_k', 2)
            collections_to_search = message.payload.get('collections', None)
            
            print(f"\n🔍 RETRIEVAL AGENT: Received request")
            print(f"   Query: '{query}'")
            print(f"   Top K: {top_k}")
            print(f"   Collections to search: {collections_to_search}")
            print(f"   Trace ID: {message.trace_id}")
            
            self.log(f"Processing retrieval request: '{query}' (top_k={top_k})")
            
            # Generate query embedding
            query_embedding = self.embedding_model.encode([query]).tolist()[0]
            
            # Search across specified collections or all collections
            all_results = []
            
            if collections_to_search:
                search_collections = collections_to_search
            else:
                search_collections = list(self.collections.keys())
            
            for collection_name in search_collections:
                if collection_name in self.collections:
                    collection = self.collections[collection_name]
                    results = collection.query(
                        query_embeddings=[query_embedding],
                        n_results=min(top_k, collection.count())
                    )
                    
                    # Format results
                    for i in range(len(results['documents'][0])):
                        all_results.append({
                            'text': results['documents'][0][i],
                            'metadata': results['metadatas'][0][i],
                            'distance': results['distances'][0][i],
                            'id': results['ids'][0][i],
                            'collection': collection_name
                        })
            
            # Sort by distance and take top_k
            all_results.sort(key=lambda x: x['distance'])
            retrieved_chunks = all_results[:top_k]
            
            self.log(f"Retrieved {len(retrieved_chunks)} relevant chunks for query")
            
            print(f"   ✅ Found {len(retrieved_chunks)} chunks")
            for i, chunk in enumerate(retrieved_chunks[:2]):
                print(f"      Chunk {i+1}: {chunk.get('text', '')[:100]}...")
            
            # Send response back to coordinator
            response_payload = {
                'query': query,
                'retrieved_chunks': retrieved_chunks,
                'status': 'success',
                'total_chunks': len(retrieved_chunks)
            }
            
            print(f"   📤 Sending response back to {message.sender}")
            
            return await self.send_message(
                receiver=message.sender,
                msg_type=MessageType.RETRIEVAL_RESPONSE,
                payload=response_payload,
                trace_id=message.trace_id
            )
            
        except Exception as e:
            self.log(f"Error processing retrieval request: {str(e)}", "ERROR")
            return await self.send_message(
                receiver=message.sender,
                msg_type=MessageType.ERROR,
                payload={'error': str(e), 'status': 'failed'},
                trace_id=message.trace_id
            )
    
    def _get_or_create_collection(self, collection_name: str):
        """Get existing collection or create new one"""
        if collection_name not in self.collections:
            try:
                # Try to get existing collection
                collection = self.chroma_client.get_collection(collection_name)
            except:
                # Create new collection
                collection = self.chroma_client.create_collection(
                    name=collection_name,
                    metadata={"hnsw:space": "cosine"}
                )
            self.collections[collection_name] = collection
        
        return self.collections[collection_name]
    
    def _sanitize_collection_name(self, file_name: str) -> str:
        """Sanitize file name for use as collection name"""
        # Remove file extension and special characters
        name = os.path.splitext(file_name)[0]
        name = ''.join(c if c.isalnum() or c in '-_' else '_' for c in name)
        return name.lower()
    
    def list_collections(self) -> List[str]:
        """Get list of all collections"""
        return list(self.collections.keys())
    
    def _load_existing_collections(self):
        """Load existing collections from persistent storage"""
        try:
            existing_collections = self.chroma_client.list_collections()
            for collection in existing_collections:
                self.collections[collection.name] = collection
            self.log(f"Loaded {len(existing_collections)} existing collections")
        except Exception as e:
            self.log(f"Error loading existing collections: {str(e)}", "ERROR")
    
    def get_collection_info(self, collection_name: str) -> Dict[str, Any]:
        """Get information about a specific collection"""
        if collection_name in self.collections:
            collection = self.collections[collection_name]
            return {
                'name': collection_name,
                'count': collection.count(),
                'metadata': collection.metadata
            }
        return None

