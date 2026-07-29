from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """
    The state that flows through the agent graph.
    `messages` accumulates the full conversation (question, tool calls,
    tool results, and the final answer) using LangGraph's built-in
    message reducer. `step_count` tracks how many agent turns have
    happened, used to enforce a hard limit on the reasoning loop.
    """
    messages: Annotated[list, add_messages]
    step_count: int