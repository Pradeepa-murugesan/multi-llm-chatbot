import os
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

def get_gemini_llm():
    """
    Return a Gemini LLM instance (Google AI Studio / Generative AI API)
    """
    return ChatGoogleGenerativeAI(
        model="gemini-1.5-pro",       
        api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0.7,
        max_output_tokens=512
    )
