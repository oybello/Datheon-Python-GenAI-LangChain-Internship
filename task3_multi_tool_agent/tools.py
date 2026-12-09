import ast
import math
import operator

from ddgs import DDGS
from langchain_core.tools import tool
from pypdf import PdfReader

import config

# ---------------------------------------------------------------------------
# Tool 1: calculator (safe: it never uses eval)
# ---------------------------------------------------------------------------
_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_FUNCTIONS = {
    "sqrt": math.sqrt, "log": math.log, "log10": math.log10, "exp": math.exp,
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "abs": abs, "round": round, "floor": math.floor, "ceil": math.ceil,
    "min": min, "max": max,
}
_CONSTANTS = {"pi": math.pi, "e": math.e}


def _evaluate(node):
    """Walk the parsed expression and compute it, allowing only safe operations."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("exponent is too large")
        return _OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_evaluate(node.operand))
    if isinstance(node, ast.Name) and node.id in _CONSTANTS:
        return _CONSTANTS[node.id]
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCTIONS and not node.keywords):
        return _FUNCTIONS[node.func.id](*[_evaluate(arg) for arg in node.args])
    raise ValueError("unsupported expression")


@tool
def calculator(expression: str) -> str:
    """Evaluate a math expression and return the exact result. Use this for ALL arithmetic.
    Supports + - * / // % ** and parentheses, plus sqrt, log, log10, exp, sin, cos, tan,
    abs, round, floor, ceil, min, max, pi and e.
    Write plain numbers only: no commas, no currency symbols, no units.
    Write a percentage as a decimal (7.5% is 0.075). Example: 12 * 850000 * 1.075"""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _evaluate(tree.body)
    except ZeroDivisionError:
        return "Calculator error: division by zero."
    except SyntaxError:
        return ("Calculator error: could not read the expression. Use plain numbers only, "
                "with no commas, currency symbols or units.")
    except (ValueError, TypeError, OverflowError) as err:
        return f"Calculator error: {err}."

    if isinstance(result, float):
        result = int(result) if result.is_integer() else round(result, 6)
    return str(result)


# ---------------------------------------------------------------------------
# Tool 2: local file reader (restricted to the data folder)
# ---------------------------------------------------------------------------
def _available_files():
    base = config.DATA_DIR.resolve()
    return sorted(
        p.name for p in base.iterdir()
        if p.is_file() and p.suffix.lower() in config.ALLOWED_EXTENSIONS
    )


@tool
def read_file(filename: str) -> str:
    """Read a local file from the data folder and return its text.
    Works with .txt, .md, .csv, .json and .pdf files.
    Give only the file name, for example 'sales_2025.csv'."""
    base = config.DATA_DIR.resolve()
    path = (base / filename).resolve()

    if not path.is_relative_to(base):
        return "Access denied: only files inside the data folder can be read."
    if not path.is_file() or path.suffix.lower() not in config.ALLOWED_EXTENSIONS:
        return (f"File not found or unsupported type: '{filename}'. "
                f"Available files: {', '.join(_available_files()) or 'none'}")

    try:
        if path.suffix.lower() == ".pdf":
            pages = PdfReader(str(path)).pages
            text = "\n".join(
                f"--- Page {i} ---\n{page.extract_text() or ''}"
                for i, page in enumerate(pages, start=1)
            )
        else:
            text = path.read_text(encoding="utf-8", errors="replace")
    except Exception as err:
        return f"Could not read '{filename}': {err}"

    if not text.strip():
        return f"'{filename}' is empty or has no readable text."
    if len(text) > config.MAX_FILE_CHARS:
        text = text[:config.MAX_FILE_CHARS] + "\n...[file truncated]"
    return text


# ---------------------------------------------------------------------------
# Tool 3: real-time web search (DuckDuckGo and other engines through ddgs, no API key)
# ---------------------------------------------------------------------------
@tool
def web_search(query: str) -> str:
    """Search the web in real time for current facts, news, prices, statistics or anything
    that may have changed recently. Returns titles, short snippets and links.
    Use a short, specific query."""
    try:
        with DDGS(timeout=config.SEARCH_TIMEOUT) as ddgs:
            results = ddgs.text(query, max_results=config.SEARCH_RESULTS)
    except Exception as err:
        return (f"Search failed ({type(err).__name__}: {str(err)[:150]}). Try a shorter or different "
                "query, or answer without searching and say that search was unavailable.")

    if not results:
        return "No results found. Try different keywords."
    lines = []
    for i, item in enumerate(results, start=1):
        lines.append(f"[{i}] {item.get('title', '')}\n    {item.get('body', '')}\n"
                     f"    Link: {item.get('href', '')}")
    return "\n".join(lines)


TOOLS = [web_search, calculator, read_file]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}
