import os
import streamlit as st
from dotenv import load_dotenv
from pathlib import Path
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_ollama import ChatOllama

env_file = Path.cwd() / ".env"
if env_file.exists():
    load_dotenv(env_file)

LLM = os.getenv("OLLAMA_LLM", "llama3")
SESSION_ID = "demo_session"
_store: dict[str, BaseChatMessageHistory] = {}

def get_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in _store:
        _store[session_id] = ChatMessageHistory()
    return _store[session_id]

model = ChatOllama(
    model=LLM,
    temperature=0.4
)
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful tutor. Keep the replies short (4-5 sentences)."),
    MessagesPlaceholder("history"),
    ("human", "{input}")
])

base = prompt | model
chatbot = RunnableWithMessageHistory(
    base,
    get_history,
    input_messages_key="input",
    history_messages_key="history"
)
cfg = {"configurable": {"session_id": SESSION_ID}}

st.title("OllamaGPT", text_alignment="center")
query = st.text_input("Enter text here")

if query:
    response = chatbot.invoke({"input": query}, config=cfg)
    st.write(response.content)