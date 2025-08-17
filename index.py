import asyncio
from typing import Any
from agents import Agent, AgentHooks, RunContextWrapper, Runner, Tool, function_tool
from agents import enable_verbose_stdout_logging
from dotenv import load_dotenv


load_dotenv()
enable_verbose_stdout_logging()

# ---------------------------
# Hooks (with event_counter)
# ---------------------------
class MyHooks(AgentHooks):
    def __init__(self, display_name: str):
        self.event_counter = 0
        self.display_name = display_name

    def _next(self):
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
# Tool
# ---------------------------
@function_tool
def add_two_numbers(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b

# ---------------------------
# Math Agent (does the work)
# ---------------------------
math_agent = Agent(
    name="Math Agent",
    instructions=(
        "You will receive 'a' and 'b' in the message. "
        "Call add_two_numbers(a, b) and return only the number."
    ),
    tools=[add_two_numbers],
    hooks=MyHooks("Math Agent"),
    model="gpt-4o-mini",
)

# ---------------------------
# Router Agent (just hands off)
# ---------------------------
router_agent = Agent(
    name="Router Agent",
    instructions=(
        "Always HAND OFF to Math Agent. "
        "In your handoff message include exactly: a=2 b=3"
    ),
    handoffs=[math_agent],
    hooks=MyHooks("Router Agent"),
    model="gpt-4o-mini",
)

# ---------------------------
# Run
# ---------------------------
async def main():
    result = await Runner.run(router_agent, "Please compute 2 + 3.")
    print("\n🎯 Final output:", result.final_output)

if __name__ == "__main__":
    asyncio.run(main())
