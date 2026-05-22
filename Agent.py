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
from simpleeval import SimpleEval

env_file = Path.cwd() / ".env"
if env_file.exists():
    load_dotenv(env_file)

LLM = os.getenv("OLLAMA_LLM", "llama3")
_CALC = re.compile(r"^[0-9+\-*/().\s]+$")
search = DuckDuckGoSearchRun()
s = SimpleEval()

@tool
def calculator(expression: str) -> str:
    """Evaluate +, -, *, / with parentheses. Example: '347 + 892'."""
    expr = expression.strip()
    if not expr or not _CALC.fullmatch(expr):
        raise ValueError("Only number, spaces, +, -, *, /, ( and ) are allowed.")
    if ("**" in expr) or ("//" in expr):
        raise ValueError("Illegal operation.")
    return str(s.eval(expr))

@tool
def web_search(query: str) -> str:
    """Search the web for the answer of user's query if answer is not already known.
    Example: 'What was the outcome of the second IPL match yesterday?'"""
    qry = query.strip()
    return search.invoke(qry)

def run_query(agent, query) -> str:
    output = agent.invoke({"messages": [HumanMessage(content=query)]})
    return (output['messages'][-1].content or "").strip()

@st.cache_resource
def load_agent():
    model = ChatOllama(
        model=LLM,
        temperature=0.4
    )
    agent = create_agent(model,
                         [calculator, web_search],
                         system_prompt="""You are a helpful assistant who performs two tasks: Calculations and web-search. If you are given an arithmetic expression, then calculate the answer. If you are asked a question whose answer you do not know, then search the web for one.""")
    return agent

st.title("Ollama Agent")
query = st.text_input("Enter your query")
agent = load_agent()

if query:
    try:
        st.write(run_query(agent, query))
    except Exception as e:
        st.error(f"Error: {e}")