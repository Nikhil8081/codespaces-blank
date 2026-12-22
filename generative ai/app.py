import os
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Answer the user's questions."),
    ("user", "Question: {question}"),
])

def generate_response(question, engine, api_key, temperature, max_tokens):
    llm = ChatGoogleGenerativeAI(
        model=engine,
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"question": question})

st.title("Gemini Q&A Chatbot")

api_key = st.sidebar.text_input("Gemini API key", type="password") or os.getenv("GOOGLE_API_KEY")
engine = st.sidebar.selectbox("Model", ["gemini-3.7-flash", "gemini-3.5-flash-lite"])
temperature = st.sidebar.slider("Temperature", 0.0, 1.0, 0.7)
max_tokens = st.sidebar.slider("Max tokens", 256, 4096, 4096)

question = st.text_input("Ask a question")

if question:
    if api_key:
        with st.spinner("Thinking..."):
            try:
                st.write(generate_response(question, engine, api_key, temperature, max_tokens))
            except Exception as e:
                st.error(f"Error: {e}")
    else:
        st.warning("Please enter your Gemini API key.")