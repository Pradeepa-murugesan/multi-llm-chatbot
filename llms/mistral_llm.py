import os
from dotenv import load_dotenv
from langchain_mistralai.chat_models import ChatMistralAI

load_dotenv()

def get_mistral_llm():
    """
    Returns a Mistral LLM instance for LangChain.
    Make sure you have your API key in the .env as MISTRAL_API_KEY.
    """
    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        raise ValueError("MISTRAL_API_KEY not found in .env")

    return ChatMistralAI(
        model="mistral-small-latest",  
        mistral_api_key=api_key,
        temperature=0.7
    )