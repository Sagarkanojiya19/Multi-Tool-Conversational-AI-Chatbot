from langgraph.graph import StateGraph, START,END
from typing import TypedDict, Annotated
from pydantic import BaseModel, Field
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

import requests
import random
from dotenv import load_dotenv
import sqlite3

#Loaded the env. variables
load_dotenv()


#creating the LLM
llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro")
#Creating the Tools
search_tool = DuckDuckGoSearchRun(region="us-en")

@tool
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """
    Perform a basic arithmetic operation on two numbers.
    supported operations: add, sub, mul, div"""

    try:
        if operation == "add":
            result = first_num + second_num
        elif operation == "sub":
            result = first_num - second_num
        elif operation == "mul":
            result = first_num * second_num
        elif operation == "div":
            if second_num == 0:
                return {"error": "Division by zero is not allowed"}
            result = first_num / second_num
        else:
            return {"error": f"Unsupported operation '{operation}'"}
        
        return {"first_num": first_num, "second_num": second_num, "operation": operation, "result": result}
    except Exception as e:
        return {"error": str(e)}
    
@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA') 
    using Alpha Vantage with API key in the URL.
    """
    url = (
        "https://www.alphavantage.co/query"
        f"?function=GLOBAL_QUOTE&symbol={symbol}&apikey=FZ5SKGZWZ509DPPZ"
    )
    r = requests.get(url)
    return r.json()

#Binding the tools with LLM
tools = [search_tool, get_stock_price, calculator]
llm_with_tools = llm.bind_tools(tools)

#Defining State
class ChatState(TypedDict):
    
    messages: Annotated[list[BaseMessage], add_messages]

#Defining Nodes
def chat_node(state: ChatState):
    
    #take user query from state
    messages = state['messages']
    #send to llm
    response = llm_with_tools.invoke(messages)
    #response store in state
    
    return {'messages':[response]}

tool_node = ToolNode(tools)
#Connecting to The DataBase
conn = sqlite3.connect(database='chatbot.db',check_same_thread=False)

# Defining checkpointer
checkpointer = SqliteSaver(conn=conn)

graph = StateGraph(ChatState)

graph.add_node('chat_node',chat_node)
graph.add_node('tools',tool_node)

graph.add_edge(START,'chat_node')
graph.add_conditional_edges('chat_node',tools_condition)
graph.add_edge('tools','chat_node')


ChatBot = graph.compile(checkpointer=checkpointer)
# CONFIG = {
#         "configurable": {"thread_id": "thread-1"}
# }
# ChatBot.invoke({'messages': [HumanMessage(content="Hi my name is Sagar")]},
#                 config= CONFIG)
def retrieve_all_threads():
    all_threads = set()
    for checkpointe in checkpointer.list(None):
        all_threads.add(checkpointe.config['configurable']['thread_id'])
    
    return list(all_threads)

# def get_chat_messages(thread_id: str):
#     """
#     Retrieve all chat messages from a specific thread.
    
#     Args:
#         thread_id: The thread ID to retrieve messages from
        
#     Returns:
#         List of messages or None if thread doesn't exist
#     """
#     config = {"configurable": {"thread_id": thread_id}}
    
#     # Get the checkpoint tuple for the thread
#     checkpoint_tuple = checkpointer.get_tuple(config)
    
#     if checkpoint_tuple:
#         # Extract messages from the checkpoint
#         messages = checkpoint_tuple.checkpoint['channel_values'].get('messages', [])
#         return messages
    
#     return None

# # Example usage:
# messages = get_chat_messages("thread-1")
# if messages:
#     for msg in messages:
#         print(f"{msg.type}: {msg.content}")


llm2 = ChatGoogleGenerativeAI(model="gemini-2.5-pro")