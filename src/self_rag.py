# src/self_rag.py
"""
Self-RAG: the model decides whether to retrieve before answering.

Standard RAG always retrieves. Self-RAG asks first:
  "Do I actually need new information to answer this?"

This matters for a chat interface because:
  - "What was candidate 1's score?" → already in conversation → no retrieval
  - "Does anyone have Go experience?" → need to search resumes → retrieve
  - "Find me a new candidate for a different role" → new search session

We implement this as a classifier that runs before each user turn,
routing to one of three handlers:
  ANSWER_FROM_MEMORY   → use conversation history + cached chunks
  RETRIEVE_AND_ANSWER  → run a new vector search, then answer
  NEW_SEARCH           → clear session, start a fresh job search
"""
import os
from enum import Enum
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()


class RetrievalDecision(Enum):
    ANSWER_FROM_MEMORY  = "memory"
    RETRIEVE_AND_ANSWER = "retrieve"
    NEW_SEARCH          = "new_search"


# ── Decision classifier ───────────────────────────────────────────────────────

DECISION_PROMPT = ChatPromptTemplate.from_template("""
You are managing a resume search assistant.

Current session state:
{session_state}

Recent conversation:
{recent_history}

New user message:
{user_message}

Decide how to handle this message. Output ONLY one of these three words:

"memory"     - The question can be answered using the conversation history
               and already-retrieved resume chunks. No new search needed.
               Examples: "what was their score?", "compare 1 and 2",
               "does the top candidate have React?", "summarize candidate 3"

"retrieve"   - The question asks about something specific in resumes that
               may not be in the current context, or asks to filter/search
               differently within the same job description.
               Examples: "do any of them have Kubernetes?",
               "which one has the most open source work?",
               "find me someone with more management experience"

"new_search" - The user wants to search for a completely different role,
               or explicitly wants to start over.
               Examples: "now find me a frontend developer",
               "search for a data scientist instead",
               "let's try a different job description", "start over"

Output only: memory, retrieve, or new_search
""")


def decide_retrieval(user_message: str,
                     memory,
                     llm) -> RetrievalDecision:
    """
    Classify the user's intent to determine whether retrieval is needed.
    """
    recent = memory.get_history_as_string()[-800:]   # last 800 chars of history
    session_state = (
        f"{memory.session.candidates_summary()}\n"
        f"Job description set: {'yes' if memory.session.job_description else 'no'}\n"
        f"Searches done: {memory.session.search_count}"
    )

    classifier = DECISION_PROMPT | llm | StrOutputParser()
    result     = classifier.invoke({
        "session_state":  session_state,
        "recent_history": recent if recent != "No previous conversation." else "None yet.",
        "user_message":   user_message,
    })

    decision_str = result.strip().lower()
    print(f"\n  Self-RAG decision: {decision_str.upper()}")

    if "new_search" in decision_str or "new" in decision_str:
        return RetrievalDecision.NEW_SEARCH
    elif "retrieve" in decision_str:
        return RetrievalDecision.RETRIEVE_AND_ANSWER
    else:
        return RetrievalDecision.ANSWER_FROM_MEMORY


# ── Response generators ───────────────────────────────────────────────────────

MEMORY_ANSWER_PROMPT = ChatPromptTemplate.from_template("""
You are an expert technical recruiter assistant in an ongoing conversation.

Resume context from this session:
{candidate_context}

Conversation so far:
{history}

User's question: {user_message}

Answer the question using the resume context and conversation history above.
Be specific — reference actual skills, projects, and experience from the resumes.
If you genuinely don't have enough information, say so clearly.
""")


RETRIEVE_ANSWER_PROMPT = ChatPromptTemplate.from_template("""
You are an expert technical recruiter assistant.

Job description context:
{job_description}

Newly retrieved resume information:
{new_context}

Full resume context from this session:
{candidate_context}

Conversation so far:
{history}

User's question: {user_message}

Answer using all available context. Be specific about what you found
in the newly retrieved information versus what was already known.
""")


def answer_from_memory(user_message: str, memory, llm) -> str:
    """Answer using only what's already in session memory."""
    chain = MEMORY_ANSWER_PROMPT | llm | StrOutputParser()
    return chain.invoke({
        "candidate_context": memory.session.get_candidate_context(),
        "history":           memory.get_history_as_string(),
        "user_message":      user_message,
    })


def retrieve_and_answer(user_message: str, memory, retriever, llm) -> str:
    """Run a new retrieval pass, then answer combining new + existing context."""
    from src.retriever import format_chunks_for_prompt

    # Use the question + job description together as the search query
    search_query = (
        f"{memory.session.job_description}\n\nSpecifically: {user_message}"
        if memory.session.job_description
        else user_message
    )

    new_docs = retriever.invoke(search_query)

    # Cache newly retrieved chunks into session
    for doc in new_docs:
        name = doc.metadata.get("candidate_name", "Unknown")
        if name not in memory.session.candidate_chunks:
            memory.session.candidate_chunks[name] = []
        if doc.page_content not in memory.session.candidate_chunks[name]:
            memory.session.candidate_chunks[name].append(doc.page_content)

    chain = RETRIEVE_ANSWER_PROMPT | llm | StrOutputParser()
    return chain.invoke({
        "job_description":   memory.session.job_description,
        "new_context":       format_chunks_for_prompt(new_docs),
        "candidate_context": memory.session.get_candidate_context(),
        "history":           memory.get_history_as_string(),
        "user_message":      user_message,
    })