
from typing import List, Dict, Optional
from langchain.memory import ConversationBufferMemory
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage
from langchain.chains import ConversationChain
from datetime import datetime

class MemoryManager:
    """
    Manages conversation memory for different sessions, including session titles.
    """
    def __init__(self):
        self.memories: Dict[str, ConversationBufferMemory] = {}
        self.session_titles: Dict[str, str] = {}

    def add_message(self, session_id: str, human: str, ai: str):
        """
        Manually adds a human-AI message pair to the session's memory with a timestamp.
        """
      
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        memory = self._get_or_create_memory(session_id)

        human_message_content = f"[{timestamp}] {human}"
        memory.chat_memory.add_user_message(human_message_content)

        if ai:
            ai_message_content = f"[{timestamp}] {ai}"
            memory.chat_memory.add_ai_message(ai_message_content)

    def _get_or_create_memory(self, session_id: str) -> ConversationBufferMemory:
        """
        Retrieves an existing memory object or creates a new one for the session.
        """
        if session_id not in self.memories:
            self.memories[session_id] = ConversationBufferMemory(return_messages=True)
        return self.memories[session_id]

    def get_memory_object(self, session_id: str) -> ConversationBufferMemory:
        """
        Public method to get the LangChain memory object for a given session.
        """
        return self._get_or_create_memory(session_id)

    def get_history(self, session_id: str) -> List[Dict[str, str]]:
        """
        Retrieves the chat history and formats it as a list of dictionaries.
        """
        memory = self._get_or_create_memory(session_id)
        messages: List[BaseMessage] = memory.chat_memory.messages
        
        history = []
        for i in range(0, len(messages), 2):
            human_msg = messages[i]
            ai_msg = messages[i+1] if (i+1) < len(messages) else None

            if isinstance(human_msg, HumanMessage) and isinstance(ai_msg, AIMessage):
                history.append({
                    "human": human_msg.content,
                    "ai": ai_msg.content
                })
        return history

    def get_all_session_titles(self) -> Dict[str, str]:
        """
        Returns a dictionary of all session IDs and their titles.
        """
        return self.session_titles
    
    def set_session_title(self, session_id: str, title: str):
        """
        Sets or updates the title for a specific session.
        """
        self.session_titles[session_id] = title

    def clear_memory(self, session_id: str):
        """
        Clears the chat history for a specific session.
        """
        if session_id in self.memories:
            self.memories[session_id].clear()
            if session_id in self.session_titles:
                del self.session_titles[session_id]