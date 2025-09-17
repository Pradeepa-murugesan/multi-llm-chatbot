from llms.groq_llm import load_groq_llm
from llms.mistral_llm import load_mistral_llm
from llms.openai_llm import load_hf_llm
from llms.cohere_llm import load_cohere_llm
from llms.ollama_llm import load_ollama_llm
from llms.openai_llm import load_openai_llm

from llms.gemini_llm import load_gemini_llm

def get_llm(provider: str):
    providers = {
        "groq": load_groq_llm,
        "mistral": load_mistral_llm,
        "huggingface": load_hf_llm,
        "cohere": load_cohere_llm,
        "ollama": load_ollama_llm,
        "openai": load_openai_llm,
        
        "gemini": load_gemini_llm,
    }
    if provider not in providers:
        raise ValueError(f"Unsupported provider: {provider}")
    return providers[provider]()
