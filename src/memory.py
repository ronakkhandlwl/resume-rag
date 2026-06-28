# src/memory.py
"""
Conversation memory for the resume chat interface.

We maintain two types of state:
  1. conversation_history  — the full chat so far (list of {role, content})
  2. session_context       — structured data from the current session:
       - shortlisted candidates and their details
       - retrieved chunks per candidate
       - the current job description

This separation matters: the LLM gets the conversation history for
dialogue continuity, and we pass structured context separately so
it doesn't get lost or paraphrased away in the history.
"""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SessionContext:
    """Structured state for the current resume search session."""
    job_description: str = ""
    shortlisted_candidates: list = field(default_factory=list)
    candidate_chunks: dict       = field(default_factory=dict)
    ranking_result: str          = ""
    search_count: int            = 0

    def add_candidate_chunks(self, candidate_name: str, chunks: list):
        """Store retrieved chunks per candidate for follow-up retrieval."""
        self.candidate_chunks[candidate_name] = [
            c.page_content for c in chunks
        ]

    def get_candidate_context(self, candidate_name: str = None) -> str:
        """
        Get resume text for a specific candidate, or all candidates.
        Used when answering follow-up questions about specific people.
        """
        if candidate_name:
            chunks = self.candidate_chunks.get(candidate_name, [])
            return f"Resume chunks for {candidate_name}:\n" + "\n---\n".join(chunks)

        all_context = []
        for name, chunks in self.candidate_chunks.items():
            all_context.append(
                f"CANDIDATE: {name}\n" + "\n---\n".join(chunks)
            )
        return "\n\n".join(all_context)

    def candidates_summary(self) -> str:
        """One-line summary of who's been shortlisted."""
        if not self.shortlisted_candidates:
            return "No candidates shortlisted yet."
        return "Shortlisted: " + ", ".join(self.shortlisted_candidates)


class ConversationMemory:
    """
    Manages conversation history and session context.

    history entries are plain dicts: {"role": "user"|"assistant", "content": "..."}
    This matches the format LangChain's ChatPromptTemplate expects directly.
    """

    def __init__(self, max_history_turns: int = 10):
        self.history: list[dict]     = []
        self.session: SessionContext = SessionContext()
        self.max_turns               = max_history_turns

    def add_user_message(self, content: str):
        self.history.append({"role": "user", "content": content})
        self._trim()

    def add_assistant_message(self, content: str):
        self.history.append({"role": "assistant", "content": content})
        self._trim()

    def _trim(self):
        """
        Keep only the last max_turns pairs.
        Older turns are dropped to stay within the LLM context window.
        """
        max_messages = self.max_turns * 2   # each turn = 1 user + 1 assistant
        if len(self.history) > max_messages:
            self.history = self.history[-max_messages:]

    def get_history_as_string(self) -> str:
        """Format history for injection into a prompt template."""
        if not self.history:
            return "No previous conversation."
        lines = []
        for msg in self.history:
            role = "You" if msg["role"] == "user" else "Assistant"
            lines.append(f"{role}: {msg['content']}")
        return "\n".join(lines)

    def get_formatted_history(self) -> list[tuple[str, str]]:
        """
        Returns history as (human, ai) pairs for LangChain's
        MessagesPlaceholder format.
        """
        pairs = []
        i     = 0
        while i < len(self.history) - 1:
            if (self.history[i]["role"]   == "user" and
                self.history[i+1]["role"] == "assistant"):
                pairs.append((
                    self.history[i]["content"],
                    self.history[i+1]["content"]
                ))
                i += 2
            else:
                i += 1
        return pairs

    def clear(self):
        self.history = []
        self.session = SessionContext()
        print("  Memory cleared. Starting fresh session.")