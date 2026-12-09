import sys
 
import config
from tools import calculator, read_file, web_search
 
results = {"pass": 0, "fail": 0, "skip": 0}
 
 
def check(name, condition):
    status = "PASS" if condition else "FAIL"
    results["pass" if condition else "fail"] += 1
    print(f"{status} - {name}")
 
 
# ---- Calculator ----
check("2 + 3 * 4 = 14", calculator.invoke({"expression": "2 + 3 * 4"}) == "14")
check("12 * 850000 * 1.075 = 10965000", calculator.invoke({"expression": "12 * 850000 * 1.075"}) == "10965000")
check("11740000 / 6 = 1956666.666667", calculator.invoke({"expression": "11740000 / 6"}) == "1956666.666667")
check("sqrt(144) = 12", calculator.invoke({"expression": "sqrt(144)"}) == "12")
check("division by zero is handled", "division by zero" in calculator.invoke({"expression": "10 / 0"}))
check("unsafe code is refused", "Calculator error" in calculator.invoke({"expression": "__import__('os').system('dir')"}))
check("commas in numbers give a helpful error", "Calculator error" in calculator.invoke({"expression": "850,000 * 2"}))
check("huge exponent is refused", "too large" in calculator.invoke({"expression": "2 ** 100000"}))
 
# ---- File reader ----
check("reads sales_2025.csv", "May,160,16000" in read_file.invoke({"filename": "sales_2025.csv"}))
missing = read_file.invoke({"filename": "nothing.txt"})
check("missing file lists the available files", "Available files" in missing and "sales_2025.csv" in missing)
check("path traversal ../config.py is blocked", "Access denied" in read_file.invoke({"filename": "../config.py"}))
check("absolute path is blocked", "Access denied" in read_file.invoke({"filename": str(config.BASE_DIR / "config.py")}))
 
# ---- Web search (needs internet; skipped if the network or DuckDuckGo is unavailable) ----
found = web_search.invoke({"query": "capital city of France"})
if found.startswith("Search failed") or found.startswith("No results"):
    results["skip"] += 1
    print("SKIP - web search (no internet or DuckDuckGo not reachable right now)")
else:
    check("web search returns results with links", "Link:" in found)
 
print(f"\n{results['pass']} passed, {results['fail']} failed, {results['skip']} skipped")
sys.exit(1 if results["fail"] else 0)
