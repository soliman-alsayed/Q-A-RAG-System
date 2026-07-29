from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import SystemMessage, HumanMessage

from agent.state import AgentState
from agent.nodes import agent_node, should_continue, tools

SYSTEM_PROMPT = """You are a course assistant with access to three tools:
- search_course_material: look up information in the course knowledge base.
- calculate: perform arithmetic calculations.
- summarize_text: condense long retrieved text before using it.

Always use search_course_material before answering questions about course
content - never answer from memory. When you have enough information,
give a clear final answer and mention which source file(s) it came from.
If searching does not turn up relevant information, say so honestly
instead of guessing.
"""

_compiled_graph = None


def build_agent_graph():
    graph = StateGraph(AgentState)

    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(tools))

    graph.set_entry_point("agent")

    graph.add_conditional_edges(
        "agent",
        should_continue,
        {"continue": "tools", "end": END}
    )
    graph.add_edge("tools", "agent")

    return graph.compile()


def get_agent():
    """
    Builds the graph once and reuses the compiled instance, since
    rebuilding it on every call is unnecessary overhead.
    """
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_agent_graph()
    return _compiled_graph


def run_agent(question):
    agent = get_agent()
    initial_state = {
        "messages": [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=question)
        ],
        "step_count": 0
    }
    final_state = agent.invoke(initial_state)
    return final_state["messages"][-1].content