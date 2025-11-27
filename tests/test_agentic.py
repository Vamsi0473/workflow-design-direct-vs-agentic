"""Tests for the agentic workflow."""

import pytest
from pathlib import Path
from agentic_workflow.models import AgentResult, ToolCall, AgentThought
from agentic_workflow.agent_example import (
    SimpleAgentOrchestrator,
    process_document_agentic
)
from agentic_workflow.tools import (
    extract_text_tool,
    summarize_tool,
    classify_tool,
    extract_metadata_tool,
    validate_results_tool,
    AVAILABLE_TOOLS
)


@pytest.fixture
def sample_pdf():
    """Create a sample PDF file for testing."""
    path = Path("test_sample_agentic.pdf")
    path.write_bytes(b"PDF mock content for testing - CONTRACT")
    yield path
    if path.exists():
        path.unlink()


@pytest.fixture
def sample_pdf_bytes():
    """Create sample PDF bytes."""
    return b"PDF mock content for testing - CONTRACT"


class TestAgenticTools:
    """Tests for agentic workflow tools."""
    
    def test_extract_text_tool(self, sample_pdf_bytes):
        """Test text extraction tool."""
        result = extract_text_tool(sample_pdf_bytes)
        
        assert result["success"] is True
        assert "text" in result
        assert result["character_count"] > 0
    
    def test_summarize_tool_long_text(self):
        """Test summarization tool with long text."""
        long_text = " ".join(["word"] * 200)
        result = summarize_tool(long_text)
        
        assert result["success"] is True
        assert "summary" in result
        assert not result["skipped"]
    
    def test_summarize_tool_short_text(self):
        """Test summarization tool skips short text."""
        short_text = "This is short"
        result = summarize_tool(short_text)
        
        assert result["success"] is True
        assert result["skipped"] is True
    
    def test_classify_tool_contract(self):
        """Test classification of contract."""
        text = "This is a LICENSE AGREEMENT"
        result = classify_tool(text)
        
        assert result["success"] is True
        assert result["document_type"] == "CONTRACT"
        assert result["confidence"] > 0.8
    
    def test_classify_tool_invoice(self):
        """Test classification of invoice."""
        text = "INVOICE #12345 AMOUNT: $100"
        result = classify_tool(text)
        
        assert result["success"] is True
        assert result["document_type"] == "INVOICE"
    
    def test_classify_tool_report(self):
        """Test classification of report."""
        text = "QUARTERLY REPORT Q4 2023"
        result = classify_tool(text)
        
        assert result["success"] is True
        assert result["document_type"] == "REPORT"
    
    def test_extract_metadata_tool(self):
        """Test metadata extraction tool."""
        text = "LICENSE AGREEMENT between A and B"
        result = extract_metadata_tool(text, "CONTRACT")
        
        assert result["success"] is True
        assert "metadata" in result
        assert result["fields_extracted"] > 0
    
    def test_validate_results_tool(self):
        """Test results validation tool."""
        metadata = {
            "document_type": "CONTRACT",
            "metadata": {"parties": "A and B"}
        }
        result = validate_results_tool(metadata)
        
        assert result["success"] is True
        assert "is_valid" in result


class TestAvailableTools:
    """Tests for available tools registry."""
    
    def test_all_tools_present(self):
        """Verify all expected tools are registered."""
        expected_tools = [
            "extract_text_tool",
            "summarize_tool",
            "classify_tool",
            "extract_metadata_tool",
            "validate_results_tool"
        ]
        
        for tool_name in expected_tools:
            assert tool_name in AVAILABLE_TOOLS
    
    def test_tool_schema(self):
        """Verify tool schema completeness."""
        for tool_name, tool_info in AVAILABLE_TOOLS.items():
            assert "name" in tool_info
            assert "description" in tool_info
            assert "parameters" in tool_info
            assert "function" in tool_info
            assert tool_info["name"] == tool_name


class TestSimpleAgentOrchestrator:
    """Tests for the agent orchestrator."""
    
    def test_agent_initialization(self):
        """Test agent initialization."""
        agent = SimpleAgentOrchestrator(verbose=False)
        
        assert agent.verbose is False
        assert agent.step_count == 0
        assert len(agent.tool_calls) == 0
    
    def test_agent_think_without_context(self):
        """Test agent reasoning without any context."""
        agent = SimpleAgentOrchestrator(verbose=False)
        
        action, reasoning = agent.think("Extract metadata from PDF")
        
        # Should suggest extracting text first
        assert action == "extract_text_tool"
    
    def test_agent_think_with_text_extracted(self):
        """Test agent reasoning when text is extracted."""
        agent = SimpleAgentOrchestrator(verbose=False)
        agent.context["text_extracted"] = True
        agent.context["text"] = "Some text"
        
        action, reasoning = agent.think("Extract metadata from PDF")
        
        # Should suggest classification next
        assert action == "classify_tool"
    
    def test_agent_prepare_tool_params(self):
        """Test parameter preparation for tools."""
        agent = SimpleAgentOrchestrator(verbose=False)
        agent.context["pdf_bytes"] = b"test"
        agent.context["text"] = "test text"
        agent.context["document_type"] = "CONTRACT"
        
        params = agent._prepare_tool_params("extract_text_tool")
        assert "pdf_bytes" in params
        
        params = agent._prepare_tool_params("classify_tool")
        assert "text" in params
    
    def test_agent_update_context(self):
        """Test context update after tool execution."""
        agent = SimpleAgentOrchestrator(verbose=False)
        
        result = {
            "success": True,
            "text": "Extracted text",
            "character_count": 100
        }
        
        agent._update_context("extract_text_tool", result)
        
        assert agent.context["text_extracted"] is True
        assert agent.context["text"] == "Extracted text"
        assert agent.context["text_length"] == 100
    
    def test_agent_execute_tool(self):
        """Test tool execution."""
        agent = SimpleAgentOrchestrator(verbose=False)
        
        result = agent.execute_tool("classify_tool", {"text": "CONTRACT"})
        
        assert result["success"] is True
        assert "document_type" in result
    
    def test_agent_execute_nonexistent_tool(self):
        """Test execution of nonexistent tool."""
        agent = SimpleAgentOrchestrator(verbose=False)
        
        result = agent.execute_tool("nonexistent_tool", {})
        
        assert result["success"] is False
        assert "error" in result
    
    def test_agent_run_full_workflow(self, sample_pdf_bytes):
        """Test agent running complete workflow."""
        agent = SimpleAgentOrchestrator(verbose=False)
        
        result = agent.run(
            goal="Extract metadata from PDF",
            pdf_bytes=sample_pdf_bytes,
            max_steps=10
        )
        
        assert isinstance(result, AgentResult)
        assert result.success is True
        assert result.total_steps > 0
        assert result.total_time_seconds > 0
        assert len(result.tool_calls) > 0
    
    def test_agent_respects_max_steps(self, sample_pdf_bytes):
        """Test that agent respects maximum steps limit."""
        agent = SimpleAgentOrchestrator(verbose=False)
        
        result = agent.run(
            goal="Extract metadata",
            pdf_bytes=sample_pdf_bytes,
            max_steps=2
        )
        
        assert result.total_steps <= 2


class TestAgenticWorkflowModels:
    """Tests for Pydantic models in agentic workflow."""
    
    def test_tool_call_model(self):
        """Test ToolCall model."""
        tool_call = ToolCall(
            tool_name="extract_text_tool",
            input_params={"pdf_bytes": b"test"},
            output={"success": True, "text": "extracted"},
            reasoning="Need to extract text",
            step_number=1
        )
        
        assert tool_call.tool_name == "extract_text_tool"
        assert tool_call.step_number == 1
    
    def test_agent_thought_model(self):
        """Test AgentThought model."""
        thought = AgentThought(
            step_number=1,
            thought="I need to extract text first",
            action="extract_text_tool",
            observation="No observations yet"
        )
        
        assert thought.action == "extract_text_tool"
        assert thought.step_number == 1
    
    def test_agent_result_model(self):
        """Test AgentResult model."""
        result = AgentResult(
            goal="Extract metadata",
            success=True,
            tool_calls=[],
            thoughts=[],
            final_result={"document_type": "CONTRACT"},
            total_steps=3,
            total_time_seconds=1.5,
            reasoning_summary="I extracted text and classified it."
        )
        
        assert result.goal == "Extract metadata"
        assert result.success is True
        assert result.total_steps == 3


class TestAgenticWorkflowDynamics:
    """Tests to verify agentic workflow dynamics."""
    
    def test_agent_makes_multiple_tool_calls(self, sample_pdf_bytes):
        """Test that agent makes multiple sequential tool calls."""
        agent = SimpleAgentOrchestrator(verbose=False)
        
        result = agent.run(
            goal="Extract metadata",
            pdf_bytes=sample_pdf_bytes
        )
        
        # Should make multiple tool calls
        assert len(result.tool_calls) > 1
        
        # Verify tool call sequence starts with extraction
        assert result.tool_calls[0].tool_name == "extract_text_tool"
    
    def test_agent_adapts_to_document_type(self, sample_pdf_bytes):
        """Test that agent's decisions adapt based on document classification."""
        agent = SimpleAgentOrchestrator(verbose=False)
        
        result = agent.run(
            goal="Extract metadata",
            pdf_bytes=sample_pdf_bytes
        )
        
        # Agent should classify and then extract metadata
        tool_names = [tc.tool_name for tc in result.tool_calls]
        
        assert "classify_tool" in tool_names
        assert "extract_metadata_tool" in tool_names
    
    def test_process_document_agentic_function(self, sample_pdf):
        """Test the main agentic workflow function."""
        result = process_document_agentic(str(sample_pdf))
        
        assert isinstance(result, AgentResult)
        assert result.success is True
        assert "document_type" in result.final_result


class TestDirectVsAgentic:
    """Comparison tests between direct and agentic workflows."""
    
    def test_agentic_flexibility(self, sample_pdf_bytes):
        """Test that agentic workflow can skip unnecessary steps."""
        agent = SimpleAgentOrchestrator(verbose=False)
        
        # Run agent which might skip summarization for short text
        result = agent.run(
            goal="Extract metadata",
            pdf_bytes=sample_pdf_bytes
        )
        
        tool_names = [tc.tool_name for tc in result.tool_calls]
        
        # Agent should intelligently decide which tools to use
        assert len(tool_names) >= 3  # Minimum steps
        assert tool_names[0] == "extract_text_tool"  # Always first
    
    def test_agentic_includes_reasoning(self, sample_pdf_bytes):
        """Test that agentic workflow includes reasoning."""
        agent = SimpleAgentOrchestrator(verbose=False)
        
        result = agent.run(
            goal="Extract metadata",
            pdf_bytes=sample_pdf_bytes
        )
        
        # Every tool call should include reasoning
        for tool_call in result.tool_calls:
            assert tool_call.reasoning
            assert len(tool_call.reasoning) > 0
        
        # Should have reasoning summary
        assert result.reasoning_summary
        assert len(result.reasoning_summary) > 0
