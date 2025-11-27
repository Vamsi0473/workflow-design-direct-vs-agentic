"""Pydantic models for the agentic workflow."""

from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime


class ToolCall(BaseModel):
    """Record of a tool call made by the agent."""
    
    tool_name: str = Field(..., description="Name of the tool called")
    input_params: Dict[str, Any] = Field(..., description="Parameters passed to tool")
    output: Dict[str, Any] = Field(..., description="Tool output")
    reasoning: str = Field(..., description="Agent's reasoning for calling this tool")
    step_number: int = Field(..., description="Sequential step number")


class AgentThought(BaseModel):
    """Record of agent's reasoning/thought process."""
    
    step_number: int = Field(..., description="Sequential step number")
    thought: str = Field(..., description="Agent's reasoning")
    action: str = Field(..., description="Action to take (tool name or 'stop')")
    observation: Optional[str] = Field(None, description="Observation from previous action")


class AgentResult(BaseModel):
    """Final result from an agentic workflow run."""
    
    goal: str = Field(..., description="Original task goal")
    success: bool = Field(..., description="Whether the task succeeded")
    tool_calls: List[ToolCall] = Field(..., description="All tool calls made")
    thoughts: List[AgentThought] = Field(..., description="Agent's reasoning process")
    final_result: Dict[str, Any] = Field(..., description="Final extracted data")
    total_steps: int = Field(..., description="Total number of steps taken")
    total_time_seconds: float = Field(..., description="Total execution time")
    reasoning_summary: str = Field(..., description="Summary of how task was accomplished")
    created_at: datetime = Field(default_factory=datetime.now, description="Timestamp")

    class Config:
        json_schema_extra = {
            "example": {
                "goal": "Extract structured metadata from a PDF document",
                "success": True,
                "tool_calls": [
                    {
                        "tool_name": "extract_text_tool",
                        "input_params": {"pdf_bytes": "..."},
                        "output": {"success": True, "text": "..."},
                        "reasoning": "Need to extract text first",
                        "step_number": 1
                    }
                ],
                "thoughts": [
                    {
                        "step_number": 1,
                        "thought": "I need to understand the document first",
                        "action": "extract_text_tool"
                    }
                ],
                "final_result": {
                    "document_type": "CONTRACT",
                    "metadata": {"parties": "..."}
                },
                "total_steps": 4,
                "total_time_seconds": 1.23,
                "reasoning_summary": "I extracted the text, classified it as a contract, and extracted relevant metadata.",
                "created_at": "2024-01-15T10:30:00"
            }
        }
