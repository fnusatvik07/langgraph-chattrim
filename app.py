import sqlite3
from typing import TypedDict, Annotated

from fastapi import FastAPI
from pydantic import BaseModel

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_core.messages import (
    SystemMessage,
    RemoveMessage,
    HumanMessage,
    AIMessage,
)
from langgraph.graph import START, END, StateGraph
from langgraph.graph.message import add_messages
from langchain_anthropic import ChatAnthropic

# -----------------------------
# Load environment variables (Anthropic API key is used here internally)
# -----------------------------
load_dotenv()


# -----------------------------
# 1. Define State
# -----------------------------
class State(TypedDict):
    messages: Annotated[list, add_messages]   # Conversation messages
    summary: str                              # Conversation summary


# -----------------------------
# 2. Build Graph (your existing code unchanged)
# -----------------------------
builder = StateGraph(State)

llm = ChatAnthropic(
    model="claude-sonnet-4-20250514",
    temperature=0,
    max_tokens=1024,
    timeout=None,
    max_retries=2
)


def chatbot(state: State) -> State:
    """Your existing chatbot node"""
    summary = state.get("summary")

    if summary:
        sys_msg = f"""
        You are continuing a conversation with a user.

        Here is a concise summary of the conversation so far:
        {summary}

        Use this summary as prior context when generating your next response. 
        Ensure the response feels natural, maintains continuity, and addresses the user’s most recent message appropriately.
        """
        messages = [SystemMessage(sys_msg)] + state["messages"]
    else:
        sys_msg = """
        You are an intelligent conversational assistant.

        Your task is to generate an appropriate follow-up response based on the full conversation provided so far. 

        Make sure to:
        1. Understand the context and flow of the entire conversation.
        2. Maintain tone, style, and continuity.
        3. Address any questions or unresolved points, if present.
        4. Keep your response coherent, relevant, and helpful.
        """
        messages = [SystemMessage(sys_msg)] + state["messages"]

    response = llm.invoke(messages)
    return {"messages": [AIMessage(content=response.content)]}


def summary(state: State) -> State:
    """Your existing summary node"""
    summary = state.get("summary")

    if summary:
        sys_msg = f"""Given this conversation summary: {summary}

        Your task:
        1. Analyze new messages provided above
        2. Identify key updates in topic, context, or user intent
        3. Integrate these updates with existing summary
        4. Maintain chronological flow and contextual relevance
        5. Focus on information essential for conversation continuity

        Generate an updated summary that maintains clarity and coherence."""
    else:
        sys_msg = """Analyze the conversation above and create a concise summary that:
        1. Captures main topics and key points discussed
        2. Preserves essential context and decisions made
        3. Notes any unresolved questions or action items
        4. Maintains chronological order of major developments

        Focus on information needed for conversation continuity."""

    message = state["messages"] + [HumanMessage(content=sys_msg)]
    response = llm.invoke(message)

    deleted_messages = [RemoveMessage(m.id) for m in state["messages"][:-2]]
    return {"messages": deleted_messages, "summary": response.content}


def should_continue(state: State) -> str:
    """Your existing conditional edge"""
    messages = state.get("messages")
    if len(messages) > 6:
        return "summary"
    return END


builder.add_node("chatbot", chatbot)
builder.add_node("summary", summary)
builder.add_edge(START, "chatbot")
builder.add_conditional_edges("chatbot", should_continue)
builder.add_edge("summary", END)

# Persistent memory
conn = sqlite3.connect("langchain.db", check_same_thread=False)
memory = SqliteSaver(conn)
graph = builder.compile(checkpointer=memory)

# -----------------------------
# 3. FastAPI Setup
# -----------------------------
app = FastAPI(title="LangGraph Chatbot API", version="1.0.0")


class ChatRequest(BaseModel):
    thread_id: str
    message: str


class ChatResponse(BaseModel):
    reply: str
    summary: str | None
    last_messages: list[str]


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """
    User sends a message, backend handles everything (Anthropic key stays hidden).
    """
    config = {"configurable": {"thread_id": req.thread_id}}
    h_message = HumanMessage(content=req.message)
    state = graph.invoke({"messages": [h_message]}, config=config)

    latest_ai = state["messages"][-1].content
    summary = state.get("summary")
    last_messages = [m.content for m in state["messages"]]

    return ChatResponse(
        reply=latest_ai,
        summary=summary,
        last_messages=last_messages
    )
