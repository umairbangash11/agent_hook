# Agent Hook

A Python project demonstrating OpenAI agents with custom hooks for monitoring and controlling agent behavior, handoffs, and tool execution.

## 🚀 Features

- **Custom Agent Hooks**: Monitor agent lifecycle events (start, end, handoff, tool execution)
- **Agent Handoffs**: Seamless transfer between agents with context preservation
- **Tool Integration**: Function-based tools with type safety
- **Structured Output**: Pydantic models for consistent data structures
- **Event Logging**: Detailed tracking of agent interactions and decisions

## 📋 Requirements

- Python 3.12+
- OpenAI API key
- Required packages: `langsmith[openai-agents]`, `openai-agents`

## 🛠️ Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd agent_hook
```

2. Install dependencies using uv (recommended):
```bash
uv sync
```

Or using pip:
```bash
pip install -r requirements.txt
```

3. Set up environment variables:
```bash
# Create a .env file with your OpenAI API key
echo "OPENAI_API_KEY=your_api_key_here" > .env
```

## 🎯 Examples

### 1. Simple Math Agent (`index.py`)
Demonstrates basic agent setup with hooks and tool usage:
- Router Agent hands off to Math Agent
- Math Agent performs calculations using tools
- Event tracking for all agent interactions

```bash
python index.py
```

### 2. Random Number Processing (`main.py`)
Shows conditional agent handoffs based on logic:
- Start Agent generates random numbers
- Conditional handoff to Multiply Agent for odd numbers
- Structured output using Pydantic models

```bash
python main.py
```

### 3. Student Admission System (`test.py`)
Complex workflow with multiple agents:
- Admission Agent checks eligibility
- Test Agent administers tests
- Enroll Agent processes successful candidates
- Comprehensive event tracking throughout the process

```bash
python test.py
```

## 🔧 Custom Hooks

The project includes a `CustomAgentHooks` class that provides:

- **Event Counter**: Tracks the sequence of events
- **Lifecycle Monitoring**: Logs agent start, end, handoff, and tool events
- **Customizable Display**: Each agent can have a unique identifier

```python
class CustomAgentHooks(AgentHooks):
    def __init__(self, display_name: str):
        self.event_counter = 0
        self.display_name = display_name

    async def on_start(self, context: RunContextWrapper, agent: Agent):
        # Log agent start
        pass

    async def on_handoff(self, context: RunContextWrapper, agent: Agent, source: Agent):
        # Log agent handoff
        pass
```

## 🏗️ Project Structure

```
agent_hook/
├── index.py          # Simple math agent example
├── main.py           # Random number processing example
├── test.py           # Student admission system example
├── pyproject.toml    # Project configuration
├── uv.lock          # Dependency lock file
└── README.md        # This file
```

## 🚦 Usage Patterns

### Basic Agent Setup
```python
from agents import Agent, AgentHooks

agent = Agent(
    name="My Agent",
    instructions="Your agent instructions here",
    tools=[your_tools],
    hooks=CustomAgentHooks("My Agent"),
    model="gpt-4o"
)
```

### Tool Definition
```python
from agents import function_tool

@function_tool
def my_tool(param: str) -> str:
    """Tool description."""
    return f"Processed: {param}"
```

### Agent Handoffs
```python
agent = Agent(
    name="Agent A",
    handoffs=[agent_b, agent_c],  # List of agents to hand off to
    # ... other configuration
)
```

## 📊 Event Tracking

The hooks system provides detailed visibility into:
- Agent lifecycle (start/end)
- Tool execution (start/end with results)
- Agent handoffs (source → target)
- Event sequencing with counters

Example output:
```
### (Router Agent) 1: Agent Router Agent started
### (Router Agent) 2: Agent Router Agent handed off to Math Agent
### (Math Agent) 1: Agent Math Agent started
### (Math Agent) 2: Agent Math Agent started tool add_two_numbers
### (Math Agent) 3: Agent Math Agent ended tool add_two_numbers with result 5
### (Math Agent) 4: Agent Math Agent ended with 5
```

## 🔑 Environment Variables

- `OPENAI_API_KEY`: Your OpenAI API key (required)

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📝 License

This project is open source and available under the [MIT License](LICENSE).

## 🆘 Support

If you encounter any issues or have questions:
1. Check the examples for usage patterns
2. Review the OpenAI agents documentation
3. Open an issue in the repository

## 🔗 Related Links

- [OpenAI Agents Documentation](https://github.com/openai/openai-agents)
- [LangSmith](https://langsmith.com/)
- [Pydantic](https://pydantic.dev/)
