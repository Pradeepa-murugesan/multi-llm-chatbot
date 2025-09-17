# llms/openai_llm.py
import os
from dotenv import load_dotenv
from langchain_community.chat_models import ChatOpenAI

load_dotenv()

def get_openai_llm():
    """
    Returns an OpenAI-based Chat LLM using the API key from .env
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not found in .env")

    llm = ChatOpenAI(
        openai_api_key=api_key,
        model="gpt-3.5-turbo",  
        temperature=0.2  
    )
    return llm
