"""
Base Agent class for the Agentic RAG system
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from mcp.protocol import MCPMessage, MCPBus, mcp_bus
import asyncio


class BaseAgent(ABC):
    """Base class for all agents in the system"""
    
    def __init__(self, name: str, bus: MCPBus = None):
        self.name = name
        self.bus = bus or mcp_bus
        self.bus.subscribe(self.name, self.handle_message)
    
    @abstractmethod
    async def handle_message(self, message: MCPMessage) -> Optional[MCPMessage]:
        """Handle incoming MCP messages"""
        pass
    
    async def send_message(self, receiver: str, msg_type: str, payload: Dict[str, Any], trace_id: Optional[str] = None):
        """Send a message via MCP bus"""
        message = MCPMessage.create(
            sender=self.name,
            receiver=receiver,
            msg_type=msg_type,
            payload=payload,
            trace_id=trace_id
        )
        await self.bus.publish(message)
        return message
    
    def log(self, message: str, level: str = "INFO"):
        """Simple logging for agents"""
        print(f"[{level}] {self.name}: {message}")
