"""LLM-orchestrated agent for document processing."""

import time
import json
import os
from pathlib import Path
from typing import Dict, Any, Optional, List
from dotenv import load_dotenv
from .models import AgentResult, ToolCall, AgentThought
from .tools import AVAILABLE_TOOLS

# Load environment variables
load_dotenv()

# Try to import OpenAI - make it optional for graceful fallback
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False


class SimpleAgentOrchestrator:
    """
    A simplified LLM-like agent that orchestrates tool calls.
    
    This demonstrates the agentic pattern where:
    1. Agent analyzes goal and available tools
    2. Agent decides which tool to call next
    3. Agent observes the result and decides next step
    4. Agent loops until goal is achieved
    
    In production, this would be replaced with an actual LLM API
    (e.g., OpenAI, Anthropic, HuggingFace) that handles the reasoning.
    
    Now supports BOTH simulated and real OpenAI API!
    """
    
    def __init__(self, verbose: bool = True, use_real_llm: bool = False):
        """
        Initialize the agent.
        
        Args:
            verbose: Whether to print detailed output
            use_real_llm: Whether to use real OpenAI API (requires OPENAI_API_KEY env var)
        """
        self.verbose = verbose
        self.tool_calls: List[ToolCall] = []
        self.thoughts: List[AgentThought] = []
        self.step_count = 0
        self.context: Dict[str, Any] = {}
        
        # LLM Configuration
        self.use_real_llm = use_real_llm and OPENAI_AVAILABLE
        self.client = None
        self.model = os.getenv("OPENAI_MODEL", "gpt-4-turbo-preview")
        self.temperature = float(os.getenv("AGENT_TEMPERATURE", "0.7"))
        self.max_tokens = int(os.getenv("AGENT_MAX_TOKENS", "500"))
        
        # Initialize OpenAI client if using real LLM
        if self.use_real_llm:
            api_key = os.getenv("OPENAI_API_KEY")
            api_base = os.getenv("OPENAI_API_ENDPOINT")
            
            if not api_key or api_key.startswith("sk-dummy"):
                if self.verbose:
                    print("⚠️  WARNING: Using dummy API key. Falling back to simulated mode.")
                    print("   To use real OpenAI API, set OPENAI_API_KEY in .env")
                self.use_real_llm = False
            else:
                try:
                    if api_base:
                        self.client = OpenAI(api_key=api_key, base_url=api_base)
                    else:
                        self.client = OpenAI(api_key=api_key)
                    if self.verbose:
                        print(f"✅ Using real OpenAI API (Model: {self.model})")
                except Exception as e:
                    if self.verbose:
                        print(f"⚠️  Failed to initialize OpenAI: {e}")
                        print("   Falling back to simulated mode.")
                    self.use_real_llm = False
    
    def think(self, goal: str, previous_observations: str = "") -> tuple[str, str]:
        """
        Decide next action using either real LLM or simulated heuristics.
        
        Args:
            goal: The task goal
            previous_observations: Results from previous steps
            
        Returns:
            Tuple of (next_action, reasoning)
        """
        if self.use_real_llm and self.client:
            return self._think_with_llm(goal, previous_observations)
        else:
            return self._think_with_heuristics(goal, previous_observations)
    
    def _think_with_llm(self, goal: str, previous_observations: str) -> tuple[str, str]:
        """
        Use real OpenAI API to decide next action.
        """
        # Build prompt for the LLM
        available_tools = self._format_available_tools()
        
        prompt = f"""You are an intelligent document processing agent. Your goal is:
{goal}

AVAILABLE TOOLS:
{available_tools}

CURRENT STATE:
- Text extracted: {self.context.get('text_extracted', False)}
- Document summarized: {self.context.get('text_summarized', False)}
- Document classified: {self.context.get('document_classified', False)}
- Metadata extracted: {self.context.get('metadata_extracted', False)}
- Results validated: {self.context.get('results_validated', False)}

OBSERVATIONS:
{previous_observations if previous_observations else "No observations yet"}

INSTRUCTIONS:
You are free to choose which tools to use based on what's needed to accomplish your goal.
- Use only the tools that are necessary
- Skip tools if they are not relevant to your goal
- You can use tools in any order that makes sense
- Stop when you believe the goal is achieved, not before

Guidelines:
1. If the document hasn't been read yet, extract text first
2. Choose tools based on WHAT YOUR GOAL ACTUALLY NEEDS
3. Don't use tools for the sake of using them
4. Be intelligent and efficient

Based on the current state and your goal, decide which tool to use next.

RESPOND ONLY with a JSON object in this format:
{{
    "tool": "tool_name",
    "reasoning": "why you chose this tool and how it helps achieve the goal"
}}

Valid tool names: extract_text_tool, summarize_tool, classify_tool, extract_metadata_tool, validate_results_tool, stop

When you believe the goal is fully achieved, respond with tool: "stop"."""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful AI agent for document processing. Always respond with valid JSON."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                response_format={"type": "json_object"}
            )
            
            # Parse the response
            response_text = response.choices[0].message.content
            response_json = json.loads(response_text)
            
            tool = response_json.get("tool", "stop")
            reasoning = response_json.get("reasoning", "Continuing task execution")
            
            if self.verbose:
                print(f"  [LLM] Tool: {tool}, Reasoning: {reasoning}")
            
            return tool, reasoning
            
        except json.JSONDecodeError as e:
            if self.verbose:
                print(f"  ⚠️  Failed to parse LLM response: {e}")
                print(f"  Falling back to heuristics")
            return self._think_with_heuristics(goal, previous_observations)
        except Exception as e:
            if self.verbose:
                print(f"  ⚠️  LLM API error: {e}")
                print(f"  Falling back to heuristics")
            return self._think_with_heuristics(goal, previous_observations)
    
    def _think_with_heuristics(self, goal: str, previous_observations: str = "") -> tuple[str, str]:
        """
        Simulate intelligent LLM reasoning using rule-based heuristics.
        Fallback when real LLM is not available.
        Agent chooses tools based on what's needed for the goal, not fixed ordering.
        """
        # Analyze goal to determine what tools are needed
        goal_lower = goal.lower()
        needs_extraction = "extract" in goal_lower or "text" in goal_lower
        needs_classification = "classif" in goal_lower or "type" in goal_lower
        needs_summary = "summar" in goal_lower
        needs_metadata = "metadata" in goal_lower or "structured" in goal_lower
        needs_validation = "validat" in goal_lower or "validate" in goal_lower
        
        # Intelligent decision tree: choose tools based on what's needed
        
        # Step 1: If extraction is needed but not done, extract first
        if needs_extraction and not self.context.get("text_extracted"):
            return "extract_text_tool", "Text extraction is needed for the goal - extracting now"
        
        # Step 2: If classification is needed but not done, classify
        if needs_classification and not self.context.get("document_classified"):
            if not self.context.get("text_extracted"):
                return "extract_text_tool", "Need to extract text before classifying"
            return "classify_tool", "Document classification is needed for the goal"
        
        # Step 3: If summary is needed but not done, summarize
        if needs_summary and not self.context.get("text_summarized"):
            if not self.context.get("text_extracted"):
                return "extract_text_tool", "Need to extract text before summarizing"
            return "summarize_tool", "Document summarization is needed for the goal"
        
        # Step 4: If metadata extraction is needed but not done, extract metadata
        if needs_metadata and not self.context.get("metadata_extracted"):
            if not self.context.get("text_extracted"):
                return "extract_text_tool", "Need to extract text before extracting metadata"
            return "extract_metadata_tool", "Structured metadata extraction is needed for the goal"
        
        # Step 5: If validation is needed but not done, validate
        if needs_validation and not self.context.get("results_validated"):
            # Need some results to validate
            if not self.context.get("text_extracted"):
                return "extract_text_tool", "Need extracted content to validate"
            return "validate_results_tool", "Result validation is needed for the goal"
        
        # If none of the specific tools match the goal, but text isn't extracted yet, extract it
        if not self.context.get("text_extracted"):
            return "extract_text_tool", "Starting with text extraction as foundation"
        
        # Goal is achieved - no more tools needed
        return "stop", "Goal achieved with necessary tools executed"
    
    def _format_available_tools(self) -> str:
        """Format available tools for the LLM prompt."""
        tools_str = ""
        for tool_name, tool_info in AVAILABLE_TOOLS.items():
            tools_str += f"- {tool_name}: {tool_info['description']}\n"
        return tools_str
    
    def execute_tool(self, tool_name: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute a tool and return its result.
        
        Args:
            tool_name: Name of the tool to execute
            params: Parameters for the tool
            
        Returns:
            Tool execution result
        """
        if tool_name not in AVAILABLE_TOOLS:
            return {
                "success": False,
                "error": f"Unknown tool: {tool_name}"
            }
        
        tool_info = AVAILABLE_TOOLS[tool_name]
        tool_func = tool_info["function"]
        
        try:
            result = tool_func(**params)
            return result
        except Exception as e:
            return {
                "success": False,
                "error": f"Tool execution error: {str(e)}"
            }
    
    def run(self, goal: str, pdf_bytes: bytes, max_steps: int = 10) -> AgentResult:
        """
        Run the agent to achieve the goal.
        
        Args:
            goal: The task to accomplish
            pdf_bytes: PDF file content
            max_steps: Maximum number of steps (prevent infinite loops)
            
        Returns:
            AgentResult with all details of the execution
        """
        start_time = time.time()
        self.step_count = 0
        self.tool_calls = []
        self.thoughts = []
        self.context = {"pdf_bytes": pdf_bytes}
        
        print("\n" + "="*60)
        print("AGENTIC WORKFLOW: LLM-Orchestrated Document Processing")
        print("="*60)
        print(f"Goal: {goal}\n")
        
        while self.step_count < max_steps:
            self.step_count += 1
            
            # Agent thinks about what to do next
            next_action, reasoning = self.think(
                goal,
                previous_observations=self._get_observations()
            )
            
            # Record agent's thought
            thought = AgentThought(
                step_number=self.step_count,
                thought=reasoning,
                action=next_action,
                observation=self._get_observations()
            )
            self.thoughts.append(thought)
            
            if self.verbose:
                print(f"[Step {self.step_count}] 🤔 Reasoning: {reasoning}")
                print(f"[Step {self.step_count}] 🔧 Action: {next_action}")
            
            # Check if agent decided to stop
            if next_action == "stop":
                if self.verbose:
                    print("\n✅ Agent determined task is complete")
                break
            
            # Prepare parameters for the tool
            params = self._prepare_tool_params(next_action)
            
            # Execute the tool
            if self.verbose:
                print(f"[Step {self.step_count}] ⚙️  Executing tool with params: {list(params.keys())}")
            
            result = self.execute_tool(next_action, params)
            
            if not result.get("success"):
                if self.verbose:
                    print(f"[Step {self.step_count}] ❌ Tool failed: {result.get('error')}")
                break
            
            # Record tool call
            tool_call = ToolCall(
                tool_name=next_action,
                input_params=params,
                output=result,
                reasoning=reasoning,
                step_number=self.step_count
            )
            self.tool_calls.append(tool_call)
            
            # Update context with results
            self._update_context(next_action, result)
            
            if self.verbose:
                print(f"[Step {self.step_count}] ✓ Result: {result.get('status', result.get('success'))}\n")
        
        # Compile final result
        total_time = time.time() - start_time
        
        final_result = {
            "document_type": self.context.get("document_type", "UNKNOWN"),
            "text_extracted": self.context.get("text_length", 0),
            "summary": self.context.get("summary", ""),
            "metadata": self.context.get("final_metadata", {}),
            "classification": self.context.get("classification", None)
        }
        
        reasoning_summary = self._generate_reasoning_summary()
        
        agent_result = AgentResult(
            goal=goal,
            success=self.step_count < max_steps,
            tool_calls=self.tool_calls,
            thoughts=self.thoughts,
            final_result=final_result,
            total_steps=self.step_count,
            total_time_seconds=total_time,
            reasoning_summary=reasoning_summary
        )
        
        print("="*60)
        print(f"✅ Agentic workflow complete in {total_time:.2f}s")
        print(f"Steps taken: {self.step_count}")
        print("="*60)
        
        return agent_result
    
    def _prepare_tool_params(self, tool_name: str) -> Dict[str, Any]:
        """Prepare parameters for a tool based on context."""
        params = {}
        
        if tool_name == "extract_text_tool":
            params["pdf_bytes"] = self.context["pdf_bytes"]
        
        elif tool_name == "summarize_tool":
            params["text"] = self.context.get("text", "")
            if len(params["text"].split()) > 100:
                params["max_length"] = 50
        
        elif tool_name == "classify_tool":
            params["text"] = self.context.get("text", "")
        
        elif tool_name == "extract_metadata_tool":
            params["text"] = self.context.get("text", "")
            params["document_type"] = self.context.get("document_type", "OTHER")
        
        elif tool_name == "validate_results_tool":
            params["metadata"] = {
                "document_type": self.context.get("document_type"),
                "metadata": self.context.get("final_metadata", {})
            }
        
        return params
    
    def _update_context(self, tool_name: str, result: Dict[str, Any]) -> None:
        """Update agent context with tool results."""
        if tool_name == "extract_text_tool":
            self.context["text"] = result.get("text", "")
            self.context["text_length"] = result.get("character_count", 0)
            self.context["text_extracted"] = True
        
        elif tool_name == "summarize_tool":
            self.context["summary"] = result.get("summary", "")
            self.context["skipped_summary"] = result.get("skipped", False)
            self.context["text_summarized"] = True
        
        elif tool_name == "classify_tool":
            self.context["document_type"] = result.get("document_type", "OTHER")
            self.context["classification"] = result
            self.context["document_classified"] = True
        
        elif tool_name == "extract_metadata_tool":
            self.context["final_metadata"] = result.get("metadata", {})
            self.context["metadata_extracted"] = True
        
        elif tool_name == "validate_results_tool":
            self.context["validation_passed"] = result.get("validation_passed", False)
            self.context["results_validated"] = True
    
    def _get_observations(self) -> str:
        """Get a summary of current observations/context."""
        obs = []
        
        if self.context.get("text_extracted"):
            obs.append(f"Text extracted: {self.context.get('text_length')} chars")
        
        if self.context.get("text_summarized"):
            obs.append("Document summarized: Yes")
        
        if self.context.get("document_classified"):
            obs.append(f"Document type: {self.context.get('document_type')}")
        
        if self.context.get("metadata_extracted"):
            meta_count = len(self.context.get("final_metadata", {}))
            obs.append(f"Metadata extracted: {meta_count} fields")
        
        return "; ".join(obs) if obs else "No observations yet"
    
    def _generate_reasoning_summary(self) -> str:
        """Generate a summary of the agent's reasoning process."""
        summary_parts = []
        
        for thought in self.thoughts:
            if thought.action != "stop":
                summary_parts.append(f"I {thought.thought.lower()}")
        
        if summary_parts:
            summary = ". Then ".join(summary_parts) + "."
        else:
            summary = "Task completed successfully."
        
        return summary


def process_document_agentic(pdf_path: str, use_real_llm: bool = None) -> AgentResult:
    """
    Agentic workflow: Let an LLM-orchestrated agent decide the steps.
    
    This demonstrates the "agentic" approach:
    1. Define available tools
    2. Agent analyzes goal and available tools
    3. Agent chooses which tool to call (based on context)
    4. Agent observes results and decides next step
    5. Loop until goal is achieved
    
    Args:
        pdf_path: Path to PDF file
        use_real_llm: Whether to use real OpenAI API (default: from env var)
        
    Returns:
        AgentResult with all execution details
    """
    # Load PDF
    pdf_path_obj = Path(pdf_path)
    if not pdf_path_obj.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    
    pdf_bytes = pdf_path_obj.read_bytes()
    
    # Determine whether to use real LLM
    if use_real_llm is None:
        use_real_llm = os.getenv("USE_REAL_LLM", "false").lower() == "true"
    
    # Create and run agent
    agent = SimpleAgentOrchestrator(verbose=True, use_real_llm=use_real_llm)
    
    goal = "Extract text, classify the document type if it is resume then summarize in 100 words, extract structured metadata, and validate the results else stop"
    result = agent.run(goal=goal, pdf_bytes=pdf_bytes)
    
    return result


# Example usage and testing
if __name__ == "__main__":
    # Use actual resume PDF from project folder
    resume_pdf = Path("Vamsi_Krishna_Resume.pdf")
    
    if not resume_pdf.exists():
        print(f"❌ Error: {resume_pdf} not found in project folder")
        print("Please ensure Vamsi_Krishna_Resume.pdf exists in the project root directory")
        exit(1)
    
    print("\n" + "="*70)
    print("AGENTIC WORKFLOW DEMO - Resume Analysis")
    print("="*70)
    print("\nAvailable modes:")
    print("1. Simulated (hardcoded heuristics) - Fast, deterministic")
    print("2. Real OpenAI API - Intelligent, adaptive (requires valid API key)")
    print("\nCurrent setting: USE_REAL_LLM =", os.getenv("USE_REAL_LLM", "false"))
    print(f"Processing file: {resume_pdf}")
    print("="*70 + "\n")
    
    # Process the document with agentic workflow
    # It will use USE_REAL_LLM env var, or you can override:
    result = process_document_agentic(str(resume_pdf), use_real_llm=None)  # Uses env var setting
    
    # Print results
    print("\n📊 Results Summary:")
    print(f"Goal: {result.goal}")
    print(f"Success: {result.success}")
    print(f"Steps taken: {result.total_steps}")
    print(f"Time: {result.total_time_seconds:.2f}s")
    print(f"Document type: {result.final_result.get('document_type')}")
    print(f"Metadata fields: {len(result.final_result.get('metadata', {}))}")
    print(f"\n📝 Document Summary (100 words):")
    print(f"{result.final_result.get('summary', 'N/A')}")
    print(f"\n🧠 Agent reasoning: {result.reasoning_summary}")
