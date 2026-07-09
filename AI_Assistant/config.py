import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

llm = ChatMistralAI(
    model="mistral-large-latest",
    api_key=os.getenv("MISTRAL_API_KEY"),
)