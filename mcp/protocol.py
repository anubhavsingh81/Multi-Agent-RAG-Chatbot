"""
Model Context Protocol (MCP) implementation for agent communication
"""
from typing import Dict, Any, Optional, List
from pydantic import BaseModel
from enum import Enum
import uuid
import asyncio
from datetime import datetime


class MessageType(str, Enum):
    INGESTION_REQUEST = "INGESTION_REQUEST"
    INGESTION_RESPONSE = "INGESTION_RESPONSE"
    RETRIEVAL_REQUEST = "RETRIEVAL_REQUEST"
    RETRIEVAL_RESPONSE = "RETRIEVAL_RESPONSE"
    LLM_REQUEST = "LLM_REQUEST"
    LLM_RESPONSE = "LLM_RESPONSE"
    ERROR = "ERROR"


class MCPMessage(BaseModel):
    """Base MCP message structure"""
    sender: str
    receiver: str
    type: MessageType
    trace_id: str
    timestamp: datetime
    payload: Dict[str, Any]
    
    @classmethod
    def create(cls, sender: str, receiver: str, msg_type: MessageType, payload: Dict[str, Any], trace_id: Optional[str] = None):
        return cls(
            sender=sender,
            receiver=receiver,
            type=msg_type,
            trace_id=trace_id or str(uuid.uuid4()),
            timestamp=datetime.now(),
            payload=payload
        )


class MCPBus:
    """In-memory message bus for MCP communication"""

    def __init__(self):
        self._subscribers: Dict[str, List[callable]] = {}
        self._message_history: List[MCPMessage] = []

    def subscribe(self, agent_name: str, callback: callable):
        """Subscribe an agent to receive messages"""
        if agent_name not in self._subscribers:
            self._subscribers[agent_name] = []
        self._subscribers[agent_name].append(callback)

    async def publish(self, message: MCPMessage):
        """Publish a message to the bus"""
        self._message_history.append(message)

        # Deliver to receiver
        if message.receiver in self._subscribers:
            for callback in self._subscribers[message.receiver]:
                try:
                    print(f"🔍 MCPBus: Delivering {message.type} to {message.receiver}")
                    response = await callback(message)
                    if response:
                        print(f"🔍 MCPBus: Got response from {message.receiver}, publishing it")
                        await self.publish(response)
                except Exception as e:
                    print(f"❌ MCPBus: Error in callback for {message.receiver}: {str(e)}")
                    error_msg = MCPMessage.create(
                        sender="MCPBus",
                        receiver=message.sender,
                        msg_type=MessageType.ERROR,
                        payload={"error": str(e), "original_message": message.dict()},
                        trace_id=message.trace_id
                    )
                    self._message_history.append(error_msg)
                    await self.publish(error_msg)

    def get_message_history(self, trace_id: Optional[str] = None) -> List[MCPMessage]:
        """Get message history, optionally filtered by trace_id"""
        if trace_id:
            return [msg for msg in self._message_history if msg.trace_id == trace_id]
        return self._message_history.copy()


# Global message bus instance
mcp_bus = MCPBus()

