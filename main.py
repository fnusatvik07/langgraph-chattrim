import sqlite3

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage, RemoveMessage, HumanMessage
from langgraph.graph import END, START, StateGraph

load_dotenv()


# conn = sqlite3.connect(':memory:')
conn = sqlite3.connect('langchain.db', check_same_thread=False)
from langgraph.graph import MessagesState
memory = SqliteSaver(conn)

llm = ChatAnthropic(
    model="claude-sonnet-4-20250514",
    temperature=0,
    max_tokens=1024,
    timeout=None,
    max_retries=2
)


class State(MessagesState):
    summary: str


def summarize_conversation(state: State) -> State:
    # Get summary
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
    
    # Delete unwanted messages, only keep the last two
    deleted_messages = [RemoveMessage(m.id) for m in state["messages"][:-2]]
    
    return {"messages": deleted_messages, "summary": response.content}


def model_invocation(state: State) -> State:
    # get summary
    summary = state.get("summary")
    
    if summary:
        sys_msg = f"Summary of previous conversation with the user: {summary}"
        
        messages = [SystemMessage(sys_msg)] + state["messages"]
        
    else:
        messages = state["messages"]
        
    response = llm.invoke(messages)
    
    return {"messages": response} 


def should_continue(state: State) -> str:
    """Return the next node to execute"""
    
    messages = state.get("messages")
    
    # Summarize the conversatoin if there are more than 6 messages
    if len(messages) > 6:
        return "summarize_conversation"
    
    # Otherwise, end
    return END

builder = StateGraph(State)

builder.add_node("conversation", model_invocation)
builder.add_node("summarize_conversation", summarize_conversation)

builder.add_edge(START, "conversation")
builder.add_conditional_edges("conversation", should_continue)
builder.add_edge("summarize_conversation", END)

graph = builder.compile(checkpointer=memory)

from IPython.display import display, Image
display(Image(graph.get_graph().draw_mermaid_png()))

config = {"configurable": {"thread_id": "1"}}


# h_message = HumanMessage(content="Hello, am Prince, how are you?")

# response = graph.invoke({"messages": [h_message]}, config=config)

# for r in response["messages"]:
#     r.pretty_print()

# h_message = HumanMessage(content="I really like Chololate")

# response = graph.invoke({"messages": [h_message]}, config=config)

# for r in response["messages"]:
#     r.pretty_print()

h_message = HumanMessage(content="What is my name?")

response = graph.invoke({"messages": [h_message]}, config=config)

for r in response["messages"]:
    r.pretty_print()