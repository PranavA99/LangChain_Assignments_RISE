import streamlit as st
import os
import PyPDF2 as pypdf
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import ChatOllama

def find_and_load_env():
    env_file = Path.cwd() / ".env"
    if env_file.exists():
        load_dotenv(env_file)
    else:
        raise Exception(".env file not found")

def extract_text_from_pdf(file) -> str:
    text: str = ""
    pdf_reader = pypdf.PdfReader(file)
    for page in pdf_reader.pages:
        text += page.extract_text()
    return text

def make_vectorstore(content: str, embed_model) -> Chroma:
    splitter = RecursiveCharacterTextSplitter(
        separators="\n",
        chunk_size=1000,
        chunk_overlap=150,
        length_function=len
    )
    chunks = splitter.split_text(content)
    embeddings = OllamaEmbeddings(
        model=embed_model,
        embed_instruction="search_text: ",
        query_instruction="search_query: "
    )
    return Chroma.from_texts(chunks, embeddings)

def main():
    find_and_load_env()
    st.title("RAG PDF Reader")
    query = st.text_input("Enter your query here")

    st.sidebar.title("PDF Upload")
    uploaded_file = st.sidebar.file_uploader("Upload your PDF file here", type=["pdf"])
    
    if uploaded_file is not None:
        st.sidebar.write("PDF file uploaded successfully!")
        text_content = extract_text_from_pdf(uploaded_file)
        vectorstore = make_vectorstore(text_content, os.getenv("OLLAMA_EMBED"))
        retriever = vectorstore.as_retriever(search_kwargs={'k': 4})
    
    def context_str(inp: dict) -> str:
        chunks = retriever.invoke(inp['question'])
        return "\n\n".join(c.page_content for c in chunks)
    
    PROMPT = ChatPromptTemplate.from_messages([
        ("system",
        "You answer using ONLY the provided context. If the answer is not in the context, say you do not know from the provided file."),
        ("human", "Context:\n{context}\n\nQuestion: {question}")
    ])
    llm = ChatOllama(
        model=os.getenv("OLLAMA_LLM", "llama3"),
        temperature=0.3
    )
    rag_chain = (
        RunnablePassthrough.assign(context=context_str)
        | PROMPT
        | llm
        | StrOutputParser()
    )
    
    if query:
        st.write(rag_chain.invoke({'question': query}))

if __name__ == "__main__":
    main()