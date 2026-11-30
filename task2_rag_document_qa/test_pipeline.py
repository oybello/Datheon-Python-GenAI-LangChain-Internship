import config
from rag import RagAssistant
 
# (question, text the answer must contain, page the sources must include)
CHECKS = [
    ("How many days of annual leave do employees get?", "21", "page 2"),
    ("Within how many days must expense claims be submitted?", "14", "page 3"),
    ("How often must passwords be changed?", "90", "page 4"),
    ("How many days a week can staff work remotely?", "2", "page 1"),
]
OUT_OF_SCOPE_QUESTION = "What is the capital of France?"
 
 
def main():
    assistant = RagAssistant()
    passed = 0
 
    for question, expected_text, expected_page in CHECKS:
        result = assistant.ask(question)
        pages = [s["page"] for s in result["sources"]]
        ok = expected_text in result["answer"] and expected_page in pages
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'} - {question}")
        print(f"    Answer : {result['answer']}")
        print(f"    Sources: {pages}")

    result = assistant.ask(OUT_OF_SCOPE_QUESTION)
    ok = result["answer"] == config.NOT_FOUND_MESSAGE and result["sources"] == []
    passed += ok
    print(f"{'PASS' if ok else 'FAIL'} - {OUT_OF_SCOPE_QUESTION}  (must be refused)")
    print(f"    Answer : {result['answer']}")
 
    total = len(CHECKS) + 1
    print(f"\n{passed}/{total} checks passed")
 
 
if __name__ == "__main__":
    main()
 
