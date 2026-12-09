import sys

from agent import build_agent_llm, run_agent

# (number, question, tools that MUST be used, text the answer must contain, tools that must NOT be used)
TESTS = [
    (1, "Read sales_2025.csv. What was the total revenue for the six months, and which month had the highest revenue?",
     ["read_file", "calculator"], ["11740000", "May"], []),
    (2, "Using office_costs.txt, what is the total cost of 12 laptops and 12 monitors including VAT and delivery?",
     ["read_file", "calculator"], ["13719000"], []),
    (3, "What is the current exchange rate between the Nigerian naira and the US dollar, and how many naira is 250 US dollars?",
     ["web_search", "calculator"], [], []),
    (4, "What is the capital of France?",
     [], ["Paris"], ["web_search", "calculator", "read_file"]),
]


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    chosen = {int(a) for a in sys.argv[1:]}          # e.g. python test_agent.py 1 4
    llm_with_tools = build_agent_llm()
    passed = total = 0

    for number, question, must_use, must_contain, must_not_use in TESTS:
        if chosen and number not in chosen:
            continue
        print("=" * 78)
        result = run_agent(question, llm_with_tools)
        used = result["tools_used"]
        answer = result["answer"].replace(",", "").replace(" ", "")

        ok = (
            result["finished"]
            and all(t in used for t in must_use)
            and all(text.replace(",", "") in answer for text in must_contain)
            and not any(t in used for t in must_not_use)
        )
        total += 1
        passed += ok
        print(f"\n{'PASS' if ok else 'FAIL'} - Test {number}   tools used: {used or 'none'}")

    print("=" * 78)
    print(f"{passed}/{total} agent checks passed")


if __name__ == "__main__":
    main()
