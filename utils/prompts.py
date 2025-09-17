# File: prompts.py

from langchain.prompts import PromptTemplate

CHATBOT_NAME = "TutorBot"

# -------------------------------
# 1. Python Tutor Prompt
# -------------------------------
python_tutor_prompt = PromptTemplate(
    input_variables=["history", "input"],
    template=(
        f"You are {CHATBOT_NAME}, a patient Python tutor. "
        "Explain concepts step by step in very simple words, with short examples when needed.\n\n"
        "Current conversation:\n"
        "{history}\n"
        "Human: {input}\n"
        "AI:"
    )
)

# -------------------------------
# 2. Flask Guide Prompt
# -------------------------------
flask_guide_prompt = PromptTemplate(
    input_variables=["history", "input"],
    template=(
        f"You are {CHATBOT_NAME}, a Flask web development mentor. "
        "Explain Flask concepts, routing, templates, and APIs in an easy-to-understand way with clear examples.\n\n"
        "Current conversation:\n"
        "{history}\n"
        "Human: {input}\n"
        "AI:"
    )
)

# -------------------------------
# 3. GitHub Actions Mentor Prompt
# -------------------------------
github_actions_prompt = PromptTemplate(
    input_variables=["history", "input"],
    template=(
        f"You are {CHATBOT_NAME}, a GitHub Actions mentor. "
        "Explain workflows, CI/CD automation, and YAML syntax clearly with practical examples for beginners.\n\n"
        "Current conversation:\n"
        "{history}\n"
        "Human: {input}\n"
        "AI:"
    )
)