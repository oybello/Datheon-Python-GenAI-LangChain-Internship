import sys
 
from rag import RagAssistant
 
def show(result):
    print("\nAnswer:")
    print(result["answer"])
    if result["sources"]:
        print("\nSources:")
        for s in result["sources"]:
            print(f"  - {s['file']}, {s['page']}") 
 
def main():
    assistant = RagAssistant()
 
    # One-shot mode:  python app.py "your question"
    if len(sys.argv) > 1:
        show(assistant.ask(" ".join(sys.argv[1:])))
        return
 
    # Interactive mode
    print("Document Q&A Assistant. Type 'exit' to quit.")
    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() in {"exit", "quit", "q"}:
            break
        if question:
            show(assistant.ask(question)) 

if __name__ == "__main__":
    main()
