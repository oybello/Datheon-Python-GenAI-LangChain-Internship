import sys

from agent import build_agent_llm, run_agent


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # safe printing of symbols such as the naira sign
    llm_with_tools = build_agent_llm()

    # One-shot mode:  python app.py "your question"
    if len(sys.argv) > 1:
        run_agent(" ".join(sys.argv[1:]), llm_with_tools)
        return

    # Interactive mode
    print("Multi-Tool AI Agent. Tools: web_search, calculator, read_file. Type 'exit' to quit.")
    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() in {"exit", "quit", "q"}:
            break
        if question:
            run_agent(question, llm_with_tools)


if __name__ == "__main__":
    main()
