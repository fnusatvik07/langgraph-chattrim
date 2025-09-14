import sqlite3
import json
from typing import TypedDict, Annotated 

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_core.messages import SystemMessage, RemoveMessage, HumanMessage, AIMessage
from langgraph.graph import START, END, StateGraph  
from langgraph.graph.message import add_messages
from langchain_anthropic import ChatAnthropic

# Load environment variables
load_dotenv()


# 1. Define State
class State(TypedDict):
    messages: Annotated[list, add_messages]   # List of conversation messages
    summary: str                              # Optional summary of past conversation


# 2. Create Graph Builder
builder = StateGraph(State)


# 3. Set Up LLM
llm = ChatAnthropic(
    model="claude-sonnet-4-20250514",
    temperature=0,
    max_tokens=1024,
    timeout=None,
    max_retries=2
)


# 4a. Chatbot Node
def chatbot(state: State) -> State:
    """Generate the next assistant reply using either summary (if available) or full messages."""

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

    # LLM call
    response = llm.invoke(messages)


    return {
        "messages": [AIMessage(content=response.content)]
    }


# 4b. Summarization Node
def summary(state: State) -> State:
    """Summarize conversation and delete older messages, keeping only the last two."""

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

    # Delete all but last two messages
    deleted_messages = [RemoveMessage(m.id) for m in state["messages"][:-2]]

    return {
        "messages": deleted_messages,
        "summary": response.content
    }


# 4c. Conditional Edge
def should_continue(state: State) -> str:
    """Decide whether to summarize or stop."""
    messages = state.get("messages")
    if len(messages) > 6:
        return "summary"
    return END


# 5. Build Graph
builder.add_node("chatbot", chatbot)
builder.add_node("summary", summary)

builder.add_edge(START, "chatbot")
builder.add_conditional_edges("chatbot", should_continue)
builder.add_edge("summary", END)


# 6. Compile Graph with Persistent Memory
conn = sqlite3.connect('langchain.db', check_same_thread=False)
memory = SqliteSaver(conn)
graph = builder.compile(checkpointer=memory)


# 7. Save Graph Visualization
with open("langgraph_flow.png", "wb") as f:
    f.write(graph.get_graph().draw_mermaid_png())



# 8. Continuous Chat Loop
# 8. Continuous Chat Loop
config = {"configurable": {"thread_id": "6"}}

print("🤖 Chatbot is ready! (type 'exit' to quit)\n")

while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit", "bye"]:
        print("👋 Goodbye!")
        break

    # Send user message into the graph
    h_message = HumanMessage(content=user_input)
    response = graph.invoke({"messages": [h_message]}, config=config)
    print(response)

    # -------------------------
    # Section 1: Latest assistant reply
    # -------------------------
    # print("Bot:", response["messages"][-1].content)

    # -------------------------
    # Section 2: Current summary
    # -------------------------
    # print("\n--- Current Summary ---")
    # print(response.get("summary", "No summary yet"))

    # -------------------------
    # Section 3: Last 2 messages in state
    # -------------------------
    # print("\n--- Last 2 Messages ---")
    # for msg in response["messages"]:
    #     role = "User" if isinstance(msg, HumanMessage) else "Bot"
    #     print(f"{role}: {msg.content}")

    # -------------------------
    # Section 4: Full state history from checkpointer
    # -------------------------
    # snapshots = list(graph.get_state_history(config))
    # print("\n--- State History ---")
    # for i, snap in enumerate(snapshots):
    #     print(f"\nStep {i}:")
    #     print("Summary:", snap.values.get("summary"))
    #     for m in snap.values.get("messages", []):
    #         role = "User" if isinstance(m, HumanMessage) else "Bot"
    #         print(f"{role}: {m.content}")
