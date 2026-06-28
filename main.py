# main.py
import sys
from src.ingest import run_ingestion
from src.chat import ResumeChatSession


WELCOME = """
╔══════════════════════════════════════════════════════════╗
║         Resume Sorter — Conversational RAG               ║
║                                                          ║
║  Phase 7: Multi-query · Reranking · CRAG · Self-RAG      ║
╠══════════════════════════════════════════════════════════╣
║  How to use:                                             ║
║  1. Paste a job description and press Enter twice        ║
║  2. Ask follow-up questions about the candidates         ║
║  3. Type a new role to start a fresh search              ║
║                                                          ║
║  Commands:  /clear   reset session                       ║
║             /history show conversation history           ║
║             /context show cached resume chunks           ║
║  Exit:      Ctrl+C                                       ║
╚══════════════════════════════════════════════════════════╝
"""


def get_multiline_input(prompt: str = "") -> str:
    """Read input until the user presses Enter twice."""
    if prompt:
        print(prompt)
    lines = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line == "" and lines and lines[-1] == "":
            break
        lines.append(line)
    return "\n".join(lines).strip()


def main():
    print("Loading vector store...")
    run_ingestion("resumes/", force_rebuild=False)

    print(WELCOME)
    session = ResumeChatSession()

    while True:
        try:
            user_input = get_multiline_input("\nYou (press Enter twice to send):")

            if not user_input:
                continue

            print("\nAssistant:")
            print("─" * 60)
            response = session.chat(user_input)
            print(response)
            print("─" * 60)

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            sys.exit(0)


if __name__ == "__main__":
    main()