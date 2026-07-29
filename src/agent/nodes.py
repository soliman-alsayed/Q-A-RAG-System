from langchain_ollama import ChatOllama

from tools.retrieval_tool import search_course_material
from tools.calculator_tool import calculate
from tools.summarizer_tool import summarize_text

AGENT_MODEL = "qwen2.5:7b-instruct"
MAX_STEPS = 6

tools = [search_course_material, calculate, summarize_text]

_llm = ChatOllama(model=AGENT_MODEL, temperature=0.1)
llm_with_tools = _llm.bind_tools(tools)


def agent_node(state):
    """
    Calls the model with the full conversation so far and the bound
    tools. The model decides whether to call a tool or return a final
    answer, based on what it sees in the message history.
    """
    response = llm_with_tools.invoke(state["messages"])
    return {
        "messages": [response],
        "step_count": state["step_count"] + 1
    }


def should_continue(state):
    """
    Routes to the tool execution node if the model's last response
    requested a tool call. Otherwise, ends the graph. Also enforces a
    hard step limit, so the agent cannot loop indefinitely if the model
    keeps requesting tools without ever settling on a final answer.
    """
    if state["step_count"] >= MAX_STEPS:
        return "end"

    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        return "continue"

    return "end"