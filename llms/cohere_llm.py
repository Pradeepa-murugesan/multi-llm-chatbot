import os
from dotenv import load_dotenv
from langchain_cohere import ChatCohere
load_dotenv()

def get_cohere_llm():
    api_key = os.getenv("COHERE_API_KEY")
    if not api_key:
        raise ValueError("COHERE_API_KEY not found in .env")
    
    return ChatCohere(
        model="command-xlarge-nightly",
        cohere_api_key=api_key,
        temperature=0.7
    )
