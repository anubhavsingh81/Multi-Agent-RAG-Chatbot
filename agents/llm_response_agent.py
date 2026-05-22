"""
LLMResponseAgent: Forms final LLM query using retrieved context and generates answers
Supports both OpenAI and Google Gemini APIs
"""
import os
from typing import Dict, Any, List, Optional
import openai
import google.generativeai as genai
from agents.base_agent import BaseAgent
from mcp.protocol import MCPMessage, MessageType


class LLMResponseAgent(BaseAgent):
    """Agent responsible for generating final responses using LLM"""
    
    def __init__(self, name: str = "LLMResponseAgent", openai_api_key: Optional[str] = None, gemini_api_key: Optional[str] = None):
        super().__init__(name)
        
        # OpenAI configuration
        self.openai_api_key = openai_api_key or os.getenv('OPENAI_API_KEY')
        if self.openai_api_key:
            openai.api_key = self.openai_api_key
        
        # Gemini configuration
        self.gemini_api_key = gemini_api_key or os.getenv('GEMINI_API_KEY')
        if self.gemini_api_key:
            genai.configure(api_key=self.gemini_api_key)
        
        # Model settings
        self.openai_model = "gpt-3.5-turbo"
        self.gemini_model = "gemini-1.5-flash"
        
        # Determine which API to use (prefer Gemini if available, then OpenAI, then fallback)
        self.api_provider = self._determine_api_provider()
        
        self.log(f"LLMResponseAgent initialized with {self.api_provider} API")
    
    async def handle_message(self, message: MCPMessage) -> Optional[MCPMessage]:
        """Handle incoming messages for LLM response generation"""
        if message.type == MessageType.LLM_REQUEST:
            return await self._process_llm_request(message)
        return None
    
    async def _process_llm_request(self, message: MCPMessage) -> MCPMessage:
        """Process LLM request with retrieved context"""
        try:
            query = message.payload.get('query', '')
            retrieved_chunks = message.payload.get('retrieved_chunks', [])
            conversation_history = message.payload.get('conversation_history', [])
            
            print(f"\n🔍 LLM AGENT: Received request")
            print(f"   Query: '{query}'")
            print(f"   Chunks: {len(retrieved_chunks)}")
            print(f"   History: {len(conversation_history)}")
            print(f"   API Provider: {self.api_provider}")
            print(f"   Trace ID: {message.trace_id}")
            
            self.log(f"Generating response for query: '{query}' with {len(retrieved_chunks)} context chunks")
            
            # Build context from retrieved chunks
            context = self._build_context(retrieved_chunks)
            
            # Create prompt
            prompt = self._create_prompt(query, context, conversation_history)
            
            # Generate response using available LLM API
            if self.api_provider == "gemini":
                response = await self._generate_gemini_response(prompt)
            elif self.api_provider == "openai":
                response = await self._generate_openai_response(prompt)
            else:
                # Fallback to simple template-based response
                response = self._generate_fallback_response(query, retrieved_chunks)
            
            # Extract source information
            sources = self._extract_sources(retrieved_chunks)
            
            response_payload = {
                'query': query,
                'response': response,
                'sources': sources,
                'context_chunks_used': len(retrieved_chunks),
                'status': 'success'
            }
            
            self.log(f"Successfully generated response with {len(sources)} sources")
            
            print(f"\n🔍 LLM AGENT: Sending response back")
            print(f"   Response length: {len(response)} chars")
            print(f"   Sources: {len(sources)}")
            print(f"   Sending to: {message.sender}")
            print(f"   Trace ID: {message.trace_id}")
            
            return await self.send_message(
                receiver=message.sender,
                msg_type=MessageType.LLM_RESPONSE,
                payload=response_payload,
                trace_id=message.trace_id
            )
            
        except Exception as e:
            self.log(f"Error generating LLM response: {str(e)}", "ERROR")
            return await self.send_message(
                receiver=message.sender,
                msg_type=MessageType.ERROR,
                payload={'error': str(e), 'status': 'failed'},
                trace_id=message.trace_id
            )
    
    def _build_context(self, retrieved_chunks: List[Dict[str, Any]]) -> str:
        """Build context string from retrieved chunks"""
        if not retrieved_chunks:
            return "No relevant context found."
        
        context_parts = []
        for i, chunk in enumerate(retrieved_chunks, 1):
            file_name = chunk.get('metadata', {}).get('file_name', 'Unknown')
            text = chunk.get('text', '')
            # Limit chunk size to 300 chars for faster processing
            context_parts.append(f"[Source {i} - {file_name}]\n{text[:300]}...")
        
        return "\n".join(context_parts)
    
    def _create_prompt(self, query: str, context: str, conversation_history: List[Dict[str, str]]) -> str:
        """Create prompt for LLM"""
        # Build conversation history
        history_text = ""
        if conversation_history:
            history_text = "\n\nPrevious conversation:\n"
            for turn in conversation_history[-3:]:  # Last 3 turns
                history_text += f"Human: {turn.get('query', '')}\n"
                history_text += f"Assistant: {turn.get('response', '')}\n"
        
        prompt = f"""You are a helpful AI assistant that answers questions based on the provided context from uploaded documents. 

Context from documents:
{context}

{history_text}

Current question: {query}

Please provide a comprehensive answer based on the context provided. If the context doesn't contain enough information to fully answer the question, say so and provide what information you can. Always cite which sources you're using in your response.

Answer:"""
        
        return prompt
    
    def _determine_api_provider(self) -> str:
        """Determine which API provider to use based on available keys"""
        if self.gemini_api_key:
            return "gemini"
        elif self.openai_api_key:
            return "openai"
        else:
            return "fallback"
    
    async def _generate_gemini_response(self, prompt: str) -> str:
        """Generate response using Google Gemini API with timeout"""
        import asyncio
        
        try:
            print(f"   🔄 Attempting Gemini API call...")
            
            # Add timeout to prevent hanging
            async def call_gemini():
                model = genai.GenerativeModel(self.gemini_model)
                self.generation_config = {
                    'temperature': 0.7,
                    'top_p': 0.8,
                    'top_k': 40,
                    'max_output_tokens': 500,
                }
                response = model.generate_content(prompt, generation_config=self.generation_config)
                return response.text.strip()
            
            # Wait max 5 seconds for Gemini response
            response = await asyncio.wait_for(call_gemini(), timeout=5.0)
            print(f"   ✅ Gemini API responded successfully")
            return response
        except asyncio.TimeoutError:
            print(f"   ⏰ Gemini API timeout after 5 seconds, using fallback")
            self.log(f"Gemini API timeout, using fallback response", "WARNING")
            return self._generate_fallback_response_from_prompt(prompt)
        except Exception as e:
            error_msg = str(e).lower()
            if "rate limit" in error_msg or "quota" in error_msg or "resource_exhausted" in error_msg:
                print(f"   🚫 Gemini API rate limited, using fallback")
                self.log(f"Gemini API rate limit hit, using fallback response", "WARNING")
                return self._generate_fallback_response_from_prompt(prompt)
            else:
                print(f"   ❌ Gemini API error: {str(e)}, using fallback")
                self.log(f"Gemini API error: {str(e)}", "ERROR")
                return self._generate_fallback_response_from_prompt(prompt)
    
    async def _generate_openai_response(self, prompt: str) -> str:
        """Generate response using OpenAI API"""
        try:
            response = openai.ChatCompletion.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a helpful AI assistant that answers questions based on provided document context."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=1000,
                temperature=0.7
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            self.log(f"OpenAI API error: {str(e)}", "ERROR")
            return self._generate_fallback_response_from_prompt(prompt)
    
    def _generate_fallback_response(self, query: str, retrieved_chunks: List[Dict[str, Any]]) -> str:
        """Generate fallback response when OpenAI API is not available"""
        if not retrieved_chunks:
            return f"I don't have enough information in the uploaded documents to answer your question about: {query}"
        
        # Simple template-based response
        sources = set()
        relevant_text = []
        
        for chunk in retrieved_chunks[:3]:  # Top 3 chunks
            file_name = chunk.get('metadata', {}).get('file_name', 'Unknown')
            sources.add(file_name)
            text = chunk.get('text', '')[:200]  # First 200 chars
            relevant_text.append(text)
        
        response = f"Based on the uploaded documents, here's what I found regarding '{query}':\n\n"
        
        for i, text in enumerate(relevant_text, 1):
            response += f"{i}. {text}...\n\n"
        
        response += f"Sources: {', '.join(sources)}"
        
        return response
    
    def _generate_fallback_response_from_prompt(self, prompt: str) -> str:
        """Generate context-aware response when API fails"""
        # Extract context from prompt
        lines = prompt.split('\n')
        context_lines = []
        current_question = ""
        
        for line in lines:
            if line.startswith('[Source'):
                context_lines.append(line)
            elif line.startswith('Current question:'):
                current_question = line.replace('Current question:', '').strip()
        
        if not context_lines:
            return f"I found information related to '{current_question}' but cannot provide a detailed response due to API limitations. Please try again later."
        
        # Build response from context
        response = f"Based on your uploaded documents, here's what I found about '{current_question}':\n\n"
        
        for i, context in enumerate(context_lines[:2], 1):  # Top 2 sources
            # Extract source name and content
            if '] - ' in context:
                source_part = context.split('] - ')[1] if '] - ' in context else context
                response += f"{i}. {source_part[:200]}...\n\n"
        
        response += "\n(Note: Detailed AI analysis temporarily unavailable due to API limits)"
        return response
    
    def _extract_sources(self, retrieved_chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract source information from retrieved chunks"""
        sources = []
        seen_files = set()
        
        for chunk in retrieved_chunks:
            metadata = chunk.get('metadata', {})
            file_name = metadata.get('file_name', 'Unknown')
            
            if file_name not in seen_files:
                sources.append({
                    'file_name': file_name,
                    'file_type': metadata.get('file_type', 'unknown'),
                    'relevance_score': 1.0 - chunk.get('distance', 0.0)  # Convert distance to relevance
                })
                seen_files.add(file_name)
        
        return sources
    
    def set_openai_api_key(self, api_key: str):
        """Set OpenAI API key"""
        self.openai_api_key = api_key
        openai.api_key = api_key
        self.api_provider = self._determine_api_provider()
        self.log(f"OpenAI API key updated, using {self.api_provider} API")
    
    def set_gemini_api_key(self, api_key: str):
        """Set Gemini API key"""
        self.gemini_api_key = api_key
        genai.configure(api_key=api_key)
        self.api_provider = self._determine_api_provider()
        self.log(f"Gemini API key updated, using {self.api_provider} API")
    
    def set_api_key(self, api_key: str, provider: str = "auto"):
        """Set API key for specified provider or auto-detect"""
        if provider == "gemini" or (provider == "auto" and api_key.startswith("AIza")):
            self.set_gemini_api_key(api_key)
        elif provider == "openai" or (provider == "auto" and api_key.startswith("sk-")):
            self.set_openai_api_key(api_key)
        else:
            # Default to OpenAI for backward compatibility
            self.set_openai_api_key(api_key)
    
    def set_model(self, model: str, provider: str = None):
        """Set model for specified provider"""
        if provider == "openai" or (provider is None and self.api_provider == "openai"):
            self.openai_model = model
            self.log(f"OpenAI model updated to: {model}")
        elif provider == "gemini" or (provider is None and self.api_provider == "gemini"):
            self.gemini_model = model
            self.log(f"Gemini model updated to: {model}")
    
    def get_api_status(self) -> Dict[str, Any]:
        """Get current API configuration status"""
        return {
            "current_provider": self.api_provider,
            "openai_configured": bool(self.openai_api_key),
            "gemini_configured": bool(self.gemini_api_key),
            "openai_model": self.openai_model,
            "gemini_model": self.gemini_model
        }
