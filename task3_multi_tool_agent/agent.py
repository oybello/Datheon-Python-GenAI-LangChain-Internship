import json
import time
from datetime import date

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool

import config
from models import get_llm
from tools import TOOLS, TOOLS_BY_NAME, _available_files

SYSTEM_PROMPT = """You are a research assistant that solves problems step by step using tools.
Today's date is {today}.

Tools you can use:
- web_search: real-time web search for current facts, news, prices and statistics.
- calculator: evaluates math expressions. Use it for ALL arithmetic, even simple sums.
- read_file: reads a local file from the data folder. Files available now: {files}.

Rules:
1. Every tool call has a required "thought" input. Fill it with ONE short sentence saying what you
   need next and why you are using that tool.
2. Use as many tools as the question needs, one step at a time. Do not guess facts that a tool
   can give you. If you can answer directly from general knowledge, answer without any tool.
3. Do not repeat a search unless the previous result did not contain what you need. For live
   figures such as exchange rates, use the first result that clearly states the number and the
   time it applies to, then stop searching: do not look for confirmation from other sites.
   If a search fails twice, answer with what you already have and say so.
4. Never do arithmetic in your head. Send every calculation to the calculator, and combine related
   steps into ONE expression when you can, for example (12 * 850000 + 12 * 210000) * 1.075 + 45000.
5. If a tool returns an error, read the message and try a corrected call, or explain the limit.
6. When you have everything you need, give the final answer. State where each fact came from
   (the file name or the website), show the key calculation in one or two lines, and for live
   figures give the date or time shown with the number.
7. Write the final answer in plain text for a console: no markdown, no asterisks, no LaTeX and no
   dollar signs. Write money like this: NGN 13,719,000."""


THOUGHT_INPUT = {
    "type": "string",
    "description": "One short sentence: what you need next and why you are using this tool.",
}


def tool_schemas_with_thought():
    """The tool definitions given to the model, each with an extra required 'thought' input."""
    schemas = []
    for t in TOOLS:
        schema = convert_to_openai_tool(t)
        params = schema["function"]["parameters"]
        params["properties"] = {"thought": dict(THOUGHT_INPUT), **params.get("properties", {})}
        params["required"] = ["thought"] + [r for r in params.get("required", []) if r != "thought"]
        schemas.append(schema)
    return schemas


def build_agent_llm():
    """The Gemini model with all tools attached."""
    return get_llm().bind_tools(tool_schemas_with_thought())


def build_system_prompt() -> str:
    files = ", ".join(_available_files()) or "none"
    return SYSTEM_PROMPT.format(today=date.today().strftime("%d %B %Y"), files=files)


def invoke_with_retry(llm, messages, attempts=3, wait=10):
    """Call the model, retrying if Gemini is busy (503) or briefly rate-limited (429)."""
    for attempt in range(1, attempts + 1):
        try:
            return llm.invoke(messages)
        except Exception as err:
            message = str(err)
            if "PerDay" in message or "per day" in message:
                raise RuntimeError(
                    "The daily free-tier quota for this model is used up. Wait for the reset "
                    "(midnight Pacific time), change GEMINI_MODEL in .env to another model, "
                    "or enable billing in Google AI Studio."
                ) from err
            temporary = any(c in message for c in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED"))
            if not temporary or attempt == attempts:
                raise
            delay = wait * attempt
            print(f"  Model is busy (attempt {attempt} of {attempts}). Retrying in {delay} seconds ...")
            time.sleep(delay)


def shorten(text, limit=900):
    text = str(text).strip()
    if len(text) <= limit:
        return text
    return f"{text[:limit]} ... [{len(text) - limit} more characters]"


def run_agent(question, llm_with_tools=None, verbose=True):
    """Run the agent loop: think -> act -> observe, repeated until the final answer."""
    if llm_with_tools is None:
        llm_with_tools = build_agent_llm()

    def say(text=""):
        if verbose:
            print(text)

    messages = [SystemMessage(content=build_system_prompt()), HumanMessage(content=question)]
    steps = []
    say(f"Question: {question}")

    for step_number in range(1, config.MAX_STEPS + 1):
        ai = invoke_with_retry(llm_with_tools, messages)
        messages.append(ai)

        # No tool requested: the model has finished and this is the final answer.
        if not ai.tool_calls:
            answer = ai.text.strip() or "(The model returned an empty answer.)"
            say("\n--- Final Answer ---")
            say(answer)
            return {"answer": answer, "steps": steps, "finished": True,
                    "tools_used": [s["tool"] for s in steps]}

        step_text = ai.text.strip()
        say(f"\n--- Step {step_number} ---")

        for call in ai.tool_calls:
            name = call["name"]
            args = dict(call["args"])
            thought = str(args.pop("thought", "")).strip() or step_text or "(no explanation given)"
            say(f"Thought: {thought}")
            say(f"Action: {name}({json.dumps(args, ensure_ascii=False)})")

            tool = TOOLS_BY_NAME.get(name)
            if tool is None:
                observation = f"Unknown tool '{name}'. Available tools: {', '.join(TOOLS_BY_NAME)}."
            else:
                try:
                    observation = tool.invoke(args)
                except Exception as err:
                    observation = f"Tool error: {err}"
            say("Observation: " + shorten(observation).replace("\n", "\n    "))

            steps.append({"step": step_number, "tool": name, "args": args,
                          "observation": str(observation)})
            messages.append(ToolMessage(content=str(observation),
                                        tool_call_id=call["id"], name=name))

    answer = f"I could not finish within {config.MAX_STEPS} steps. Try a simpler question."
    say("\n--- Stopped ---")
    say(answer)
    return {"answer": answer, "steps": steps, "finished": False,
            "tools_used": [s["tool"] for s in steps]}
