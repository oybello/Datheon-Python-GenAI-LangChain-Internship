# Task 3: Multi-Tool Autonomous AI Agent

Part of the **Datheon Python + Generative AI & LangChain Internship**.

A console AI agent that **decides for itself** which tool to use, runs it, reads the result and continues until it can answer. It has three tools: real-time web search, a safe Python calculator and a local file reader. For every question it prints its reasoning chain: **Thought, Action, Observation, Final Answer**.

**Status:** complete and verified. 13 of 13 tool checks and 3 of 3 agent checks pass, plus a live web-search run (see [Verification](#7-verification-and-evidence)).

---

## 1. Problem statement and how it was solved

> Implement a LangChain or function-calling agent equipped with tools: real-time web search (DuckDuckGo/Tavily), a Python math calculator, and a local file reader.
> **Suggested approach:** define LangChain tools, bind them to an LLM, and run an agent executor loop displaying the reasoning chain (thought, action, observation, final answer).
> **Expected deliverable:** console AI agent that autonomously chooses and invokes tools to solve compound research queries.

| Requirement | How it is met | Where |
|---|---|---|
| Real-time web search | `web_search` tool using the `ddgs` library (DuckDuckGo and other engines, no API key) | `tools.py` |
| Python math calculator | `calculator` tool that parses expressions safely (never uses `eval`) | `tools.py` |
| Local file reader | `read_file` tool restricted to the `data/` folder (txt, md, csv, json, pdf) | `tools.py` |
| Define LangChain tools | `@tool` functions with clear descriptions | `tools.py` |
| Bind tools to an LLM | `bind_tools` on the Gemini chat model | `agent.py` |
| Agent executor loop | Hand-written think, act, observe loop | `agent.py` |
| Display the reasoning chain | Prints Thought, Action, Observation and Final Answer for each step | `agent.py` |
| Compound research queries | Chains tools across steps, for example file then calculator, or web search then calculator | `test_agent.py` |

---

## 2. How it works

```
Question
   |
   v
[ Gemini thinks ] --- needs a tool? --- NO ---> FINAL ANSWER
   ^                      |
   |                     YES
   |                      v
   |            run the tool (web_search / calculator / read_file)
   |                      |
   +---- Observation <----+
```

1. The question and a system prompt (rules, today's date, available files) go to the model.
2. If the model wants a tool, it returns a **tool call**: the tool's name, its inputs and a one-sentence `thought`.
3. The program prints the Thought and the Action, runs the tool, and prints the Observation.
4. The result goes back to the model, which decides the next step.
5. When the model answers without requesting a tool, that answer is the Final Answer.
6. A step limit (`MAX_STEPS = 8`) stops runaway loops.

### Why a hand-written loop

The task suggests an agent executor. In LangChain 1.x the old `AgentExecutor` is legacy, and newer helpers hide the loop inside a library call. The loop here is about 40 lines. It does what an executor does (call the model, run the requested tools, feed the results back), is easy to read and explain, and prints the reasoning chain exactly as the task requires.

### Why the Thought is a required tool input

During testing, Gemini made tool calls without writing any explanation, so the Thought lines were empty. Asking for "Thought:" text in the prompt did not change that. The fix was to give every tool an extra **required** input called `thought`. The model fills it in reliably, the program prints it as the Thought, and removes it before running the tool, so the tools themselves are unchanged.

---

## 3. Project structure

```
task3_multi_tool_agent/
├── .env                  secret API key and model name (not uploaded)
├── .gitignore
├── requirements.txt      package versions
├── config.py             settings and limits
├── models.py             the Gemini chat model
├── tools.py              the three tools
├── agent.py              the agent loop, system prompt and retry logic
├── app.py                console agent (one question or interactive)
├── test_tools.py         offline tests of the tools (no AI model needed)
├── test_agent.py         live tests of the whole agent
├── data/                 files the agent may read
│   ├── sales_2025.csv
│   ├── office_costs.txt
│   └── project_notes.md
└── evidence/             screenshots and text results of the test runs
```

### What each file does

| File | Purpose |
|---|---|
| `config.py` | Reads `.env`; holds the model name, `DATA_DIR`, `MAX_STEPS` (8), `MAX_FILE_CHARS` (6000), `SEARCH_RESULTS` (5), `SEARCH_TIMEOUT` (30 seconds) and the allowed file types. |
| `models.py` | `get_llm()` returns the Gemini chat model. Changing the model means editing one line in `.env`. |
| `tools.py` | Defines `web_search`, `calculator` and `read_file`, plus the `TOOLS` list used by the agent. |
| `agent.py` | `SYSTEM_PROMPT` (the agent's rules), `tool_schemas_with_thought` and `build_agent_llm` (attach the tools and the required `thought` input), `invoke_with_retry` (retry on temporary Gemini errors) and `run_agent` (the loop). |
| `app.py` | Ask one question (`python app.py "question"`) or chat interactively (`python app.py`). |
| `test_tools.py` | 13 checks of the tools themselves, including the security checks. |
| `test_agent.py` | Four live questions that check which tools the agent chose and that the answer contains the right figure. |
| `data/` | Sample files with numbers that can be checked by hand. |

---

## 4. The three tools

### `calculator`
Evaluates arithmetic safely. The expression is parsed into a tree and only numbers, `+ - * / // % **`, parentheses, constants (`pi`, `e`) and a short list of maths functions (`sqrt`, `log`, `max`, `round` and others) are allowed. Anything else, such as `__import__('os')`, is refused. Huge exponents are refused so a request cannot freeze the computer. Errors come back as readable text so the model can correct itself.

### `read_file`
Reads `.txt`, `.md`, `.csv`, `.json` and `.pdf` files from the `data/` folder only. Paths such as `../config.py` or an absolute path are refused, which stops the agent from being tricked into reading secrets such as `.env`. If a file is not found, the message lists the files that do exist. Long files are cut at 6000 characters.

### `web_search`
Searches the web through the `ddgs` library, which is the engine behind LangChain's DuckDuckGo integration. It is wrapped as a LangChain `@tool` that returns numbered results with titles, snippets and links. The wait time is set to 30 seconds because the library's default of 5 seconds caused timeouts on a slower connection. Failures return a readable message instead of crashing the agent.

---

## 5. Model used and why

| Role | Model | Notes |
|---|---|---|
| Chat model (decides tools, writes the answer) | `gemini-3.5-flash-lite` | Set by `GEMINI_MODEL` in `.env` |
| Framework | LangChain (`langchain-core`, `langchain-google-genai`) | Tool definitions and Gemini tool calling |
| Search library | `ddgs` | No API key needed |

### Why `gemini-3.5-flash-lite`

1. **It supports function calling,** which the agent needs: the model returns a structured request naming the tool and its inputs, instead of free text that must be parsed.
2. **The work is simple for the model.** At each step it only chooses a tool, fills in its inputs and, at the end, writes a short answer from the observations. A small, fast, low-cost tier is enough, and a larger model would add cost without adding accuracy.
3. **An agent makes several model requests per question,** one per step plus the final answer. A lightweight model keeps each step quick, and it was already the working model from Task 2.
4. **Earlier testing in this internship showed the limits of the free tier.** `gemini-3.8-flash` hit a 20-requests-per-day limit and frequent overload errors, so the lighter model was used instead. The model name lives in `.env`, so changing it needs no code change.

---

## 6. Setup and how to run

**Requirements:** Python 3.12 (tested on 3.12.10) and a Google Gemini API key from Google AI Studio.

> Python 3.12 is recommended. On a much newer Python, `pip install` can fail because some dependencies have no pre-built Windows version and would need a C++ compiler.

```
cd task3_multi_tool_agent
python -m venv venv
venv\Scripts\activate.bat
pip install -r requirements.txt
```

Create a `.env` file in the folder (no quotes, no spaces around `=`):

```
GEMINI_API_KEY=your_real_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

Never commit `.env`; it is excluded by `.gitignore`.

### Run

```
python test_tools.py                      # tool tests, no AI model needed
python app.py "your question"             # ask one question
python app.py                             # interactive mode, type exit to leave
python test_agent.py                      # all four live agent tests
python test_agent.py 1 2 4                # only some tests, to save model requests
```

### Example output

```
Question: Using office_costs.txt, what is the total cost of 12 laptops and 12 monitors including VAT and delivery?

--- Step 1 ---
Thought: I need to read office_costs.txt to find the prices of laptops, monitors, VAT, and delivery.
Action: read_file({"filename": "office_costs.txt"})
Observation: Office equipment price list (all prices in NGN) ...

--- Step 2 ---
Thought: Calculate the total cost including equipment, VAT on equipment, and flat delivery fee.
Action: calculator({"expression": "(12 * 850000 + 12 * 210000) * 1.075 + 45000"})
Observation: 13719000

--- Final Answer ---
The total cost is NGN 13,719,000.

Source of prices and terms: office_costs.txt
Calculation: (12 * 850,000 + 12 * 210,000) * 1.075 + 45,000 = 13,719,000
```

---

## 7. Verification and evidence

The sample files have numbers that can be checked by hand:

| Question | Expected | Result |
|---|---|---|
| Total revenue in `sales_2025.csv` | NGN 11,740,000 | PASS |
| Month with the highest revenue | May (NGN 2,560,000) | PASS |
| 12 laptops and 12 monitors with VAT and delivery (`office_costs.txt`) | NGN 13,719,000 | PASS |
| "What is the capital of France?" | Paris, using no tool | PASS |
| Current USD to NGN rate, and 250 dollars in naira (live web search) | Live rate x 250 | PASS |

**Results**
- `test_tools.py`: **13 passed, 0 failed, 0 skipped**
- `test_agent.py 1 2 4`: **3/3 agent checks passed**
- The live web-search question was run through the console app (to save free-tier model requests), and it used `web_search` then `calculator`.

**Evidence**
- Text transcription of all runs: [`evidence/test_results.txt`](evidence/test_results.txt)
- Tool tests: [`evidence/test_tools.png`](evidence/test_tools.png)
- Agent tests: [`evidence/agent_test_results.png`](evidence/agent_test_results.png)
- Live web search run: [`evidence/agent_web_search.png`](evidence/agent_web_search.png)

### How to verify it yourself

1. Run `python test_tools.py`. The last line should read `13 passed, 0 failed, 0 skipped`. These tests need no AI model.
2. Run `python test_agent.py 1 2 4`. The last line should read `3/3 agent checks passed`.
3. Ask a question that needs the web, and check the Thought, Action, Observation chain on screen.
4. Check the arithmetic by hand against the data files, as shown in the table above.
5. Try to break it: ask the agent to read `../config.py`. The file reader refuses.

---

## 8. Error handling and troubleshooting

`agent.py` wraps each model call in `invoke_with_retry`. It waits and retries a few times on temporary Gemini errors (server busy 503, short rate limit 429). When the error says the **daily** free quota is used up, retrying cannot help, so it stops at once with a clear message. Tool errors are returned to the model as observations, so a failed search or a bad calculator input does not crash the agent.

| Problem | Cause and fix |
|---|---|
| `Search failed (TimeoutException ...)` | The search engines answered too slowly. Raise `SEARCH_TIMEOUT` in `config.py`, turn off any VPN or proxy, or try another network. |
| `Search failed (... No results found ...)` | The search engines returned nothing for that query. The agent tries another query. |
| `getaddrinfo failed` or connection errors | No internet or DNS problem on the computer. Reconnect, flush DNS (`ipconfig /flushdns`) or try another network. |
| `503 UNAVAILABLE` | Gemini is overloaded. The retry waits and tries again. |
| `429` with "requests per day" | Daily free quota used up. Wait for the reset (midnight Pacific time), change `GEMINI_MODEL`, or enable billing. |
| `404` or "model not found" | Check `GEMINI_MODEL` in `.env`. |
| API key error (400 or 403) | `.env` must be named exactly `.env`, sit in this folder and contain `GEMINI_API_KEY=key` with no quotes or spaces. |
| `Access denied` from `read_file` | Working as designed: only files inside `data/` can be read. |
| Calculator says "could not read the expression" | The input had commas, currency symbols or percent signs. The model retries with plain numbers. |
| "I could not finish within 8 steps" | The question was too broad or a tool kept failing. Read the steps above it, or simplify the question. |
| `pip install` fails with "Failed to build" | Python is too new. Use Python 3.12 and recreate the venv. |

---

## 9. Design decisions

1. **Hand-written agent loop** instead of the legacy `AgentExecutor`: transparent, short and easy to explain.
2. **Function calling instead of parsing text:** the model returns structured tool requests, which is more reliable than reading free text.
3. **Required `thought` input on every tool,** so the reasoning chain is always shown.
4. **Clear tool descriptions:** the model chooses tools from their names and descriptions, so the descriptions tell it exactly when to use each tool and how to format inputs.
5. **Safe calculator:** parsing instead of `eval`, so the model or text from a web page cannot run arbitrary code.
6. **Locked file reader:** it can only read inside `data/`, which protects secrets such as `.env`.
7. **Tool errors become observations,** so the agent can recover instead of crashing.
8. **A step limit and a prompt rule against repeated searches** keep the number of model requests low.
9. **A system prompt with today's date,** so words like "current" and "today" have meaning.
10. **Two kinds of tests:** tool tests that need no model (free and repeatable) and live agent tests that check the tool choices and the final figures.

---

## 10. Limitations and possible improvements

**Limitations**
- Search quality depends on the search engines; the model can still misread a result, so important figures should be checked at the source.
- Live figures change from day to day, so web-search answers cannot be compared with a fixed expected value.
- The agent has no memory between questions.
- Every step costs a model request, so complex questions use the free-tier allowance quickly.
- The console display shortens each search result for readability; the agent itself receives the full text.

**Possible improvements**
- Add Tavily as a second search tool and compare it with DuckDuckGo.
- Turn the Task 2 RAG assistant into a fourth tool, so the agent can answer from PDFs as well as the web.
- Add conversation memory so follow-up questions work.
- Add a human-approval step before the agent runs any tool.
- Return the final answer as a structured object (as in Task 1) with the answer, sources and calculations.
- Rebuild the same agent with LangChain's `create_agent` helper and compare it with the hand-written loop.
