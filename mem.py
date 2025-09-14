import sqlite3
import json

from typing import TypedDict,Annotated 
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_core.messages import SystemMessage, RemoveMessage, HumanMessage, AIMessage

from langgraph.graph import START,END,StateGraph  
from langgraph.graph.message import add_messages
from langchain_anthropic import ChatAnthropic

from dotenv import load_dotenv

load_dotenv()

#1. Create State

class State(TypedDict):
    messages: Annotated[list,add_messages]
    summary: str

#2. Create State Graph

builder=StateGraph(State)

#3. Set Up LLM 

llm = ChatAnthropic(
    model="claude-sonnet-4-20250514",
    temperature=0,
    max_tokens=1024,
    timeout=None,
    max_retries=2
)

#4. Create Nodes

def chatbot(state:State)->State:
    conversation=state.get("messages")

    sys_msg = """You are an intelligent conversational assistant.

    Your task is to generate an appropriate follow-up response based on the full conversation provided below. 

    Make sure to:
    1. Understand the context and flow of the entire conversation.
    2. Maintain tone, style, and continuity.
    3. Address any questions or unresolved points, if present.
    4. Keep your response coherent, relevant, and helpful.
    """

    message = conversation + [HumanMessage(content=sys_msg)]

    response=llm.invoke(message)

    return {
        **state,
        "messages": [AIMessage(content=response.content)]
    }


# 5. Connect Nodes and Edges

builder.add_node("chatbot", chatbot)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)

#6. Compile

conn = sqlite3.connect('langchain.db', check_same_thread=False)
memory = SqliteSaver(conn)

graph = builder.compile(checkpointer=memory)

#7. Print Graph

with open("langgraph_flow.png", "wb") as f:
    f.write(graph.get_graph().draw_mermaid_png())

#8. Conversation

config = {"configurable": {"thread_id": "1"}}

h_message = HumanMessage(content="What is USA")

response = graph.invoke({"messages": [h_message]}, config=config)

print(response)
snapshots = list(graph.get_state_history(config))

with open("state_history.json", "w") as f:
    json.dump(str(snapshots), f, indent=2)


# for r in response["messages"]:
#     r.pretty_print()














