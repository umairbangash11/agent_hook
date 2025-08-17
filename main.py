import asyncio
import random
from typing import Any
from pydantic import BaseModel
from agents import Agent, AgentHooks, RunContextWrapper, Runner, Tool, function_tool
from dotenv import load_dotenv
from agents import enable_verbose_stdout_logging

enable_verbose_stdout_logging()


load_dotenv()  # expects OPENAI_API_KEY in .env

class CustomAgentHooks(AgentHooks):
    def __init__(self, display_name: str):
        self.event_counter = 0
        self.display_name = display_name

    async def on_start(self, context: RunContextWrapper, agent: Agent) -> None:
        self.event_counter += 1
        print(f"### ({self.display_name}) {self.event_counter}: Agent {agent.name} started")

    async def on_end(self, context: RunContextWrapper, agent: Agent, output: Any) -> None:
        self.event_counter += 1
        print(f"### ({self.display_name}) {self.event_counter}: Agent {agent.name} ended with output {output}")

    async def on_handoff(self, context: RunContextWrapper, agent: Agent, source: Agent) -> None:
        self.event_counter += 1
        print(f"### ({self.display_name}) {self.event_counter}: Agent {source.name} handed off to {agent.name}")

    async def on_tool_start(self, context: RunContextWrapper, agent: Agent, tool: Tool) -> None:
        self.event_counter += 1
        print(f"### ({self.display_name}) {self.event_counter}: Agent {agent.name} started tool {tool.name}")

    async def on_tool_end(self, context: RunContextWrapper, agent: Agent, tool: Tool, result: Any) -> None:
        self.event_counter += 1
        print(f"### ({self.display_name}) {self.event_counter}: Agent {agent.name} ended tool {tool.name} with result {result}")

@function_tool
def random_number(upper: int) -> int:
    """Generate a random number from 0 to upper (inclusive)."""
    return random.randint(0, upper)

@function_tool
def multiply_by_two(x: int) -> int:
    """Simple multiplication by two."""
    return x * 2

class FinalResult(BaseModel):
    number: int

multiply_agent = Agent(
    name="Multiply Agent",
    instructions=(
        "You will be handed an integer in the user's message. "
        "Call multiply_by_two with that integer, then return FinalResult with field 'number'. "
        "Return only the structured output."
    ),
    tools=[multiply_by_two],
    output_type=FinalResult,
    hooks=CustomAgentHooks(display_name="Multiply Agent"),
    model="gpt-4o",
)

start_agent = Agent(
    name="Start Agent",
    instructions=(
        "Call random_number to sample an integer within the user's range. "
        "If the sampled number is EVEN, return FinalResult(number=<the sampled number>) and stop. "
        "If the sampled number is ODD, hand off to Multiply Agent and include the sampled number "
        "verbatim in your handoff message so it can multiply it. "
        "Always produce FinalResult as the final output."
    ),
    tools=[random_number],
    output_type=FinalResult,
    handoffs=[multiply_agent],
    hooks=CustomAgentHooks(display_name="Start Agent"),
    model="gpt-4o",
)

async def main() -> None:
    user_input = input("Enter a max number: ")
    try:
        max_number = int(user_input)
        result = await Runner.run(
            start_agent,
            input=f"Generate a random number between 0 and {max_number}.",
        )
        # Print the structured result
        print("Final output:", result.final_output)  # -> FinalResult(number=...)
    except ValueError:
        print("Please enter a valid integer.")
        return

    print("Done!")

if __name__ == "__main__":
    asyncio.run(main())
