"""
IngestionAgent: Parses and preprocesses documents of various formats
"""
import os
import io
from typing import Dict, Any, List, Optional
from pathlib import Path
import pandas as pd
import PyPDF2
from docx import Document
from pptx import Presentation
from agents.base_agent import BaseAgent
from mcp.protocol import MCPMessage, MessageType
import uuid


class IngestionAgent(BaseAgent):
    """Agent responsible for document parsing and preprocessing"""
    
    def __init__(self, name: str = "IngestionAgent"):
        super().__init__(name)
        self.supported_formats = ['.pdf', '.docx', '.pptx', '.csv', '.txt', '.md']
        self.log("IngestionAgent initialized")
    
    async def handle_message(self, message: MCPMessage) -> Optional[MCPMessage]:
        """Handle incoming messages for document ingestion"""
        if message.type == MessageType.INGESTION_REQUEST:
            return await self._process_ingestion_request(message)
        return None
    
    async def _process_ingestion_request(self, message: MCPMessage) -> MCPMessage:
        """Process document ingestion request"""
        try:
            file_path = message.payload.get('file_path')
            file_content = message.payload.get('file_content')
            file_name = message.payload.get('file_name', 'unknown')
            
            self.log(f"Processing ingestion request for: {file_name}")
            
            # Extract text based on file type
            if file_path:
                self.log(f"Extracting text from file path: {file_path}")
                text_content = await self._extract_text_from_file(file_path)
            elif file_content:
                self.log(f"Extracting text from file content: {len(file_content)} bytes")
                text_content = await self._extract_text_from_content(file_content, file_name)
            else:
                raise ValueError("No file path or content provided")
            
            self.log(f"Extracted {len(text_content)} characters of text from {file_name}")
            
            # Chunk the text
            chunks = self._chunk_text(text_content, chunk_size=1000, overlap=200)
            self.log(f"Created {len(chunks)} chunks from {file_name}")
            
            # Create metadata
            metadata = {
                'file_name': file_name,
                'file_type': Path(file_name).suffix.lower(),
                'total_chunks': len(chunks),
                'original_length': len(text_content)
            }
            
            response_payload = {
                'chunks': chunks,
                'metadata': metadata,
                'status': 'success'
            }
            
            self.log(f"Successfully processed {file_name}: {len(chunks)} chunks created")
            
            # Send chunks to RetrievalAgent for storage
            await self.send_message(
                receiver="RetrievalAgent",
                msg_type=MessageType.INGESTION_RESPONSE,
                payload=response_payload,
                trace_id=message.trace_id
            )
            
            # Also send response back to coordinator
            return await self.send_message(
                receiver=message.sender,
                msg_type=MessageType.INGESTION_RESPONSE,
                payload=response_payload,
                trace_id=message.trace_id
            )
            
        except Exception as e:
            self.log(f"Error processing ingestion request: {str(e)}", "ERROR")
            return await self.send_message(
                receiver=message.sender,
                msg_type=MessageType.ERROR,
                payload={'error': str(e), 'status': 'failed'},
                trace_id=message.trace_id
            )
    
    async def _extract_text_from_file(self, file_path: str) -> str:
        """Extract text from a file based on its extension"""
        file_ext = Path(file_path).suffix.lower()
        
        if file_ext == '.pdf':
            return self._extract_from_pdf(file_path)
        elif file_ext == '.docx':
            return self._extract_from_docx(file_path)
        elif file_ext == '.pptx':
            return self._extract_from_pptx(file_path)
        elif file_ext == '.csv':
            return self._extract_from_csv(file_path)
        elif file_ext in ['.txt', '.md']:
            return self._extract_from_text(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_ext}")
    
    async def _extract_text_from_content(self, content: bytes, file_name: str) -> str:
        """Extract text from file content bytes"""
        file_ext = Path(file_name).suffix.lower()
        
        if file_ext == '.pdf':
            return self._extract_from_pdf_bytes(content)
        elif file_ext == '.docx':
            return self._extract_from_docx_bytes(content)
        elif file_ext == '.pptx':
            return self._extract_from_pptx_bytes(content)
        elif file_ext == '.csv':
            return self._extract_from_csv_bytes(content)
        elif file_ext in ['.txt', '.md']:
            return content.decode('utf-8')
        else:
            raise ValueError(f"Unsupported file format: {file_ext}")
    
    def _extract_from_pdf(self, file_path: str) -> str:
        """Extract text from PDF file"""
        text = ""
        with open(file_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
        return text
    
    def _extract_from_pdf_bytes(self, content: bytes) -> str:
        """Extract text from PDF bytes"""
        text = ""
        pdf_reader = PyPDF2.PdfReader(io.BytesIO(content))
        for page in pdf_reader.pages:
            text += page.extract_text() + "\n"
        return text
    
    def _extract_from_docx(self, file_path: str) -> str:
        """Extract text from DOCX file"""
        doc = Document(file_path)
        text = ""
        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"
        return text
    
    def _extract_from_docx_bytes(self, content: bytes) -> str:
        """Extract text from DOCX bytes"""
        doc = Document(io.BytesIO(content))
        text = ""
        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"
        return text
    
    def _extract_from_pptx(self, file_path: str) -> str:
        """Extract text from PPTX file"""
        prs = Presentation(file_path)
        text = ""
        for slide in prs.slides:
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    text += shape.text + "\n"
        return text
    
    def _extract_from_pptx_bytes(self, content: bytes) -> str:
        """Extract text from PPTX bytes"""
        prs = Presentation(io.BytesIO(content))
        text = ""
        for slide in prs.slides:
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    text += shape.text + "\n"
        return text
    
    def _extract_from_csv(self, file_path: str) -> str:
        """Extract text from CSV file"""
        df = pd.read_csv(file_path)
        return df.to_string()
    
    def _extract_from_csv_bytes(self, content: bytes) -> str:
        """Extract text from CSV bytes"""
        df = pd.read_csv(io.BytesIO(content))
        return df.to_string()
    
    def _extract_from_text(self, file_path: str) -> str:
        """Extract text from TXT/MD file"""
        with open(file_path, 'r', encoding='utf-8') as file:
            return file.read()
    
    def _chunk_text(self, text: str, chunk_size: int = 1000, overlap: int = 200) -> List[Dict[str, Any]]:
        """Split text into overlapping chunks"""
        chunks = []
        start = 0
        chunk_id = 0
        
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end]
            
            # Try to break at sentence boundaries
            if end < len(text):
                last_period = chunk_text.rfind('.')
                last_newline = chunk_text.rfind('\n')
                break_point = max(last_period, last_newline)
                
                if break_point > start + chunk_size // 2:
                    chunk_text = text[start:start + break_point + 1]
                    end = start + break_point + 1
            
            chunks.append({
                'id': str(uuid.uuid4()),
                'text': chunk_text.strip(),
                'start_pos': start,
                'end_pos': end,
                'chunk_index': chunk_id
            })
            
            start = end - overlap
            chunk_id += 1
        
        return chunks
