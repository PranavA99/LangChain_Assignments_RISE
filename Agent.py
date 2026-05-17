import os
import re
import streamlit as st
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from langchain_community.tools import DuckDuckGoSearchRun

env_file = Path.cwd() / ".env"
if env_file.exists():
    load_dotenv(env_file)

LLM = os.getenv("OLLAMA_LLM", "llama3")
_CALC = re.compile(r"^[0-9+\-*/().\s]+$")
search = DuckDuckGoSearchRun()

@tool
def calculator(expression: str) -> str:
    """Evaluate +, -, *, / with parentheses. Example: '347 + 892'."""
    expr = expression.strip()
    if not expr or _CALC.fullmatch(expr):
        raise ValueError("Only number, spaces, +, -, *, /, ( and ) are allowed.")
    if ("**" in expr) or ("//" in expr):
        raise ValueError("Illegal operation.")
    return str(eval(expr, {"__builtins__": {}}, {}))

@tool
def web_search(query: str) -> str:
    """Search the web for th answer of user's query if answer is not already known.
    Example: 'What was the outcome of the second IPL match yesterday?'"""
    qry = query.strip()
    return search.invoke(qry)

def run_query(agent, query) -> str:
    output = agent.invoke({"messages": [HumanMessage(content=query)]})
    return (output['messages'][-1].content or "").strip()

st.title("Ollama Agent")
query = st.text_input("Enter your query")

model = ChatOllama(
    model=LLM,
    temperature=0.4
)
agent = create_agent(model, [calculator, web_search])

if query:
    st.write(run_query(agent, query))