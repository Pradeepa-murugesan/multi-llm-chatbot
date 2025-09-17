
from flask import Flask, render_template, request, jsonify, session
import uuid
from utils.prompts import python_tutor_prompt, github_actions_prompt, flask_guide_prompt
from utils.memory_management import MemoryManager
from llms.groq_llm import get_groq_llm
from llms.gemini_llm import get_gemini_llm
from llms.openai_llm import get_openai_llm
from llms.mistral_llm import get_mistral_llm
from llms.cohere_llm import get_cohere_llm
from datetime import datetime

from langchain.chains import ConversationChain

app = Flask(__name__)
app.secret_key = 'your_super_secret_key' 

memory_manager = MemoryManager()

llm_providers = {
    "Groq": get_groq_llm,
    "Gemini": get_gemini_llm,
    "OpenAI": get_openai_llm,
    "Mistral": get_mistral_llm,
    "Cohere": get_cohere_llm,
   
}

prompts = {
    "Python Tutor": python_tutor_prompt,
    "Flask Tutor": flask_guide_prompt,
    "Git Tutor": github_actions_prompt,
}


@app.route("/")
def index():
    """Renders the main chat interface."""
    return render_template("index.html")

@app.route("/get_sessions", methods=["GET"])
def get_sessions():
    """Returns a list of all chat sessions and their titles."""
    titles = memory_manager.get_all_session_titles()
    return jsonify(titles)

@app.route("/get_history", methods=["POST"])
def get_history():
    """Returns the full history for a given session ID."""
    data = request.json
    session_id = data.get("session_id")
    history = memory_manager.get_history(session_id)
    return jsonify({"history": history})

@app.route("/clear_session", methods=["POST"])
def clear_session():
    """Clears the history for a given session ID."""
    data = request.json
    session_id = data.get("session_id")
    memory_manager.clear_memory(session_id)
    return jsonify({"status": "success"})
def generate_session_title(question: str, llm) -> str:
    """
    Uses an LLM to create a short, meaningful session title based on the user's first question.
    """
    prompt = f"Generate a short, descriptive title (5 words max) for this chat question:\n{question}"
    title = llm.invoke(prompt).content.strip()
    return title

@app.route("/chat", methods=["POST"])
def chat():
    """Handles new chat messages and returns the AI's response."""
    data = request.json
    question = data.get("question")
    session_id = data.get("session_id")
    selected_llm_name = data.get("llm_name")
    selected_prompt_name = data.get("prompt_name")
    
    if not question or not session_id or not selected_llm_name or not selected_prompt_name:
        return jsonify({"error": "Missing required parameters"}), 400

    try:
        llm = llm_providers[selected_llm_name]()

        if session_id not in memory_manager.get_all_session_titles():
            title = generate_session_title(question, llm)
          
            current_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            full_title = f"[{current_datetime}] {title}"
            
            # CORRECTED: Pass the single 'full_title' to the method.
            memory_manager.set_session_title(session_id, full_title)

        # Re-initializing the LLM here is redundant and should be removed.
        # It's better to keep the first llm = llm_providers...() line.
        # llm = llm_providers[selected_llm_name]()
        PROMPT = prompts[selected_prompt_name]
        
        conversation = ConversationChain(
            llm=llm,
            prompt=PROMPT,
            memory=memory_manager.get_memory_object(session_id),
            verbose=False
        )

        response = conversation.predict(input=question)
        memory_manager.add_message(session_id, human=question, ai=response)
        
        # This will now correctly return the full title with the date.
        return jsonify({"response": response, "new_title": memory_manager.get_all_session_titles()[session_id]})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)