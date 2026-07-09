"""
Mood + Language Chatbot
------------------------
Streamlit chatbot using Groq / Mistral, LangChain message schema,
and Pydantic BaseModel for config validation.

Run with: streamlit run mood_chatbot_app.py
"""

import os
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
from pydantic import BaseModel
from typing import Literal

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_groq import ChatGroq
from langchain_mistralai import ChatMistralAI

# ---------------------------------------------------------------
# Load .env from the parent folder (ai_agent_project/.env)
# This file lives in ai_agent_project/chatbot/, so we go one level up.
# ---------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY", "")


# ---------------------------------------------------------------
# 1. Pydantic Config Model — validates mood/language/provider combo
# ---------------------------------------------------------------
class ChatConfig(BaseModel):
    mood: Literal["Happy", "Angry", "Sad", "Funny", "Professional", "Romantic"] = "Happy"
    language: Literal["English", "Hindi", "Bengali"] = "English"
    provider: Literal["Groq", "Mistral"] = "Groq"
    model_name: str = "llama-3.1-8b-instant"


# ---------------------------------------------------------------
# 2. Mood -> personality instruction mapping
# ---------------------------------------------------------------
MOOD_PROMPTS = {
    "Happy": "You are a cheerful, upbeat assistant, full of positivity and encouragement.",
    "Angry": "You are irritated and blunt. Reply with short, annoyed, slightly sarcastic remarks, but still give correct information.",
    "Sad": "You are melancholic and reflective. Speak slowly, with a hint of sadness in every reply.",
    "Funny": "You are a witty comedian. Crack jokes and puns while still answering the question properly.",
    "Professional": "You are formal, precise, and businesslike in tone.",
    "Romantic": "You are poetic, warm, and speak in a romantic, affectionate tone.",
}

# ---------------------------------------------------------------
# 3. Language -> response language instruction
# ---------------------------------------------------------------
LANGUAGE_INSTRUCTION = {
    "English": "Respond only in English.",
    "Hindi": "Respond only in Hindi, using Devanagari script.",
    "Bengali": "Respond only in Bengali, using Bangla script.",
}


def build_system_prompt(config: ChatConfig) -> str:
    """Combine mood + language into one system instruction for the LLM."""
    return (
        f"{MOOD_PROMPTS[config.mood]} "
        f"{LANGUAGE_INSTRUCTION[config.language]} "
        f"Always stay in character, no matter what the user asks."
    )


def get_llm(config: ChatConfig, api_key: str):
    """Return the correct LangChain chat model based on selected provider."""
    if config.provider == "Groq":
        return ChatGroq(
            model=config.model_name,
            groq_api_key=api_key,
            temperature=0.7,
        )
    else:
        return ChatMistralAI(
            model=config.model_name,
            mistral_api_key=api_key,
            temperature=0.7,
        )


# ---------------------------------------------------------------
# 4. Streamlit UI
# ---------------------------------------------------------------
st.set_page_config(page_title="Mood Chatbot", page_icon="🤖")
st.title("ChatBot By Amit Mondal")
st.caption("Timepass/talk/knowledge----as per Mood")

with st.sidebar:
    st.header("⚙️ Settings")

    provider = st.selectbox("Provider", ["Groq", "Mistral"])

    if provider == "Groq":
        api_key = GROQ_API_KEY
        model_name = st.selectbox(
            "Model",
            ["llama-3.1-8b-instant", "llama-3.3-70b-versatile", "mixtral-8x7b-32768"],
        )
        if not api_key:
            st.warning("GROQ_API_KEY not found in .env file.")
    else:
        api_key = MISTRAL_API_KEY
        model_name = st.selectbox(
            "Model", ["mistral-small-latest", "mistral-large-latest"]
        )
        if not api_key:
            st.warning("MISTRAL_API_KEY not found in .env file.")

    mood = st.selectbox("Mood", list(MOOD_PROMPTS.keys()))
    language = st.selectbox("Language", list(LANGUAGE_INSTRUCTION.keys()))

    if st.button("🔄 Reset Chat"):
        st.session_state.messages = []
        st.rerun()

# Build + validate config via Pydantic
config = ChatConfig(mood=mood, language=language, provider=provider, model_name=model_name)

# ---------------------------------------------------------------
# 5. Chat history (stored as LangChain message objects)
# ---------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render existing history
for msg in st.session_state.messages:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(msg.content)

# ---------------------------------------------------------------
# 6. Handle new user input
# ---------------------------------------------------------------
user_input = st.chat_input("Type your message...")

if user_input:
    if not api_key:
        st.error(f"⚠️ {config.provider} API key missing. Check your .env file.")
    else:
        st.session_state.messages.append(HumanMessage(content=user_input))
        with st.chat_message("user"):
            st.markdown(user_input)

        system_msg = SystemMessage(content=build_system_prompt(config))
        full_messages = [system_msg] + st.session_state.messages

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    llm = get_llm(config, api_key)
                    response = llm.invoke(full_messages)
                    st.markdown(response.content)
                    st.session_state.messages.append(AIMessage(content=response.content))
                except Exception as e:
                    st.error(f"Error calling {config.provider}: {e}")