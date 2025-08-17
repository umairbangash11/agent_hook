import asyncio
import random
from typing import Any, Optional
from pydantic import BaseModel
from agents import Agent, AgentHooks, RunContextWrapper, Runner, Tool, function_tool
from agents import enable_verbose_stdout_logging
from dotenv import load_dotenv

load_dotenv()  # expects OPENAI_API_KEY in .env

enable_verbose_stdout_logging()

# ---------------------------
# Tiny "database": who is eligible to take test
# ---------------------------
PIAIC_ELIGIBLE = {"PIAIC-001": True, "PIAIC-002": False}  # True = eligible to attempt test

# ---------------------------
# Hooks (with event_counter)
# ---------------------------
class CustomHooks(AgentHooks):
    def __init__(self, display_name: str):
        self.event_counter = 0
        self.display_name = display_name

    def _next(self) -> int:
        self.event_counter += 1
        return self.event_counter

    async def on_start(self, context: RunContextWrapper, agent: Agent):
        print(f"### ({self.display_name}) {self._next()}: Agent {agent.name} started")

    async def on_end(self, context: RunContextWrapper, agent: Agent, output: Any):
        print(f"### ({self.display_name}) {self._next()}: Agent {agent.name} ended with {output}")

    async def on_handoff(self, context: RunContextWrapper, agent: Agent, source: Agent):
        print(f"### ({self.display_name}) {self._next()}: Agent {source.name} handed off to {agent.name}")

    async def on_tool_start(self, context: RunContextWrapper, agent: Agent, tool: Tool):
        print(f"### ({self.display_name}) {self._next()}: Agent {agent.name} started tool {tool.name}")

    async def on_tool_end(self, context: RunContextWrapper, agent: Agent, tool: Tool, result: Any):
        print(f"### ({self.display_name}) {self._next()}: Agent {agent.name} ended tool {tool.name} with result {result}")

# ---------------------------
# Tools
# ---------------------------
@function_tool
def check_eligibility(student_id: str) -> bool:
    """Return True if student is eligible to attempt the test."""
    return PIAIC_ELIGIBLE.get(student_id, False)

@function_tool
def take_test(student_id: str) -> int:
    """Return a random test score between 50 and 100."""
    return random.randint(50, 100)

@function_tool
def grant_admission(student_id: str) -> dict:
    """Grant admission to a passing student."""
    return {"student_id": student_id, "admitted": True}

# ---------------------------
# Final structured output
# ---------------------------
class FinalResult(BaseModel):
    status: str                 # 'rejected' or 'tested' or 'admitted'
    student_id: str
    score: Optional[int] = None
    passed: Optional[bool] = None
    reason: Optional[str] = None

# ---------------------------
# Enroll Agent (runs only if test passed)
# ---------------------------
enroll_agent = Agent(
    name="Enroll Agent",
    instructions=(
        "You will receive student_id and a passing score. "
        "Call grant_admission(student_id). "
        "Return FinalResult(status='admitted', student_id, score, passed=True). "
        "Return only the structured output."
    ),
    tools=[grant_admission],
    output_type=FinalResult,
    hooks=CustomHooks("Enroll Agent"),
    model="gpt-4o",
)

# ---------------------------
# Test Agent
# ---------------------------
test_agent = Agent(
    name="Test Agent",
    instructions=(
        "You will receive a valid student_id. "
        "Call take_test(student_id) to get score. "
        "If score >= 70, HAND OFF to Enroll Agent with student_id and score. "
        "If score < 70, return FinalResult(status='rejected', student_id, score, passed=False, reason='failed test'). "
        "Return only the structured output."
    ),
    tools=[take_test],
    output_type=FinalResult,
    handoffs=[enroll_agent],
    hooks=CustomHooks("Test Agent"),
    model="gpt-4o",
)

# ---------------------------
# Admission Agent (first step)
# ---------------------------
admission_agent = Agent(
    name="Admission Agent",
    instructions=(
        "User provides a student_id. "
        "Call check_eligibility(student_id). "
        "If False, return FinalResult(status='rejected', student_id, reason='not eligible'). "
        "If True, HAND OFF to Test Agent with the same student_id."
    ),
    tools=[check_eligibility],
    output_type=FinalResult,
    handoffs=[test_agent],
    hooks=CustomHooks("Admission Agent"),
    model="gpt-4o-mini",
)

# ---------------------------
# Runner
# ---------------------------
async def main():
    student_id = input("Enter PIAIC Student ID (PIAIC-001 or PIAIC-002): ").strip()
    result = await Runner.run(admission_agent, f"Check and process admission for {student_id}")
    print("\n🎯 Final output:", result.final_output)

if __name__ == "__main__":
    asyncio.run(main())
