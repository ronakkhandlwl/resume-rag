# src/chat.py
"""
The main conversational loop — ties memory, Self-RAG, and the
advanced chain together into a coherent chat experience.
"""
import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from src.memory import ConversationMemory
from src.self_rag import (
    decide_retrieval, RetrievalDecision,
    answer_from_memory, retrieve_and_answer,
)

load_dotenv()


def get_llm(temperature: float = 0.2):
    return ChatOllama(                                  # ← changed
        model=os.getenv("OLLAMA_MODEL", "qwen3:8b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=temperature,
    )



class ResumeChatSession:
    """
    A stateful chat session for the resume sorter.

    Conversation flow:
      Turn 1:  User pastes a job description
               → full advanced pipeline (multi-query + rerank + CRAG)
               → returns ranked candidates
               → stores chunks in session memory

      Turn 2+: User asks follow-up questions
               → Self-RAG decides: memory / retrieve / new_search
               → answers accordingly
               → history grows turn by turn
    """

    def __init__(self):
        from src.chain import build_advanced_chain
        from src.retriever import get_retriever

        self.memory    = ConversationMemory(max_history_turns=10)
        self.llm       = get_llm()
        self.retriever = get_retriever(k=6)
        self.chain     = build_advanced_chain(use_multi_query=True)

        print("  Chat session initialized.")
        print("  Start by pasting a job description to search for candidates.\n")

    def _initial_search(self, job_description: str) -> str:
        """
        Run the full advanced pipeline for the first turn.
        Stores results and chunks in session memory.
        """
        from src.retriever import get_retriever
        from src.reranker import rerank

        # Run the full pipeline
        result = self.chain.invoke({"job_description": job_description})

        # Update session state
        self.memory.session.job_description = job_description
        self.memory.session.ranking_result  = result
        self.memory.session.search_count   += 1

        # Retrieve and cache chunks for follow-up questions
        # (retriever already ran inside the chain, but we need the docs here too)
        raw_docs = self.retriever.invoke(job_description)
        for doc in raw_docs:
            name = doc.metadata.get("candidate_name", "Unknown")
            if name not in self.memory.session.candidate_chunks:
                self.memory.session.candidate_chunks[name] = []
            self.memory.session.candidate_chunks[name].append(doc.page_content)

        # Extract shortlisted names from the result text (simple heuristic)
        self.memory.session.shortlisted_candidates = _extract_candidate_names(result)

        return result

    def chat(self, user_message: str) -> str:
        """
        Process one turn of conversation.
        Returns the assistant's response.
        """
        user_message = user_message.strip()
        if not user_message:
            return "Please type something."

        # Handle special commands
        if user_message.lower() in ["/clear", "/reset", "start over", "reset"]:
            self.memory.clear()
            return "Session cleared. Paste a new job description to start."

        if user_message.lower() == "/history":
            return self.memory.get_history_as_string()

        if user_message.lower() == "/context":
            return self.memory.session.get_candidate_context()[:1000] + "..."

        # First turn: treat any long message (>50 chars) as a job description
        is_first_turn = not self.memory.session.job_description
        is_job_description = len(user_message) > 50 and is_first_turn

        if is_job_description:
            print("\n  Detected job description — running full search pipeline...")
            response = self._initial_search(user_message)

        else:
            # Self-RAG: decide how to handle follow-up
            decision = decide_retrieval(user_message, self.memory, self.llm)

            if decision == RetrievalDecision.NEW_SEARCH:
                print("\n  Starting new search session...")
                self.memory.clear()
                self.memory.session.job_description = user_message
                response = self._initial_search(user_message)

            elif decision == RetrievalDecision.RETRIEVE_AND_ANSWER:
                print("\n  Retrieving additional context...")
                response = retrieve_and_answer(
                    user_message, self.memory, self.retriever, self.llm
                )

            else:  # ANSWER_FROM_MEMORY
                print("\n  Answering from session memory...")
                response = answer_from_memory(
                    user_message, self.memory, self.llm
                )

        # Store in history
        self.memory.add_user_message(user_message)
        self.memory.add_assistant_message(response)

        return response


def _extract_candidate_names(ranking_text: str) -> list[str]:
    """
    Pull candidate names from the ranking output.
    Looks for lines like "RANK 1: John Smith"
    """
    import re
    names = re.findall(r"RANK\s+\d+:\s*(.+)", ranking_text)
    return [n.strip() for n in names if n.strip()]