import re
import time
 
from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import config
from models import get_embeddings, get_llm
 
SYSTEM_PROMPT  = """You are a careful assistant that answers questions strictly from the context below.
 
Rules:
- Use ONLY the context. Never use outside knowledge.
- Every context passage starts with a number in square brackets, like [1].
  After each fact in your answer, cite the passage number(s) it came from, like [2].
- If the context does not contain the answer, reply with exactly this sentence and nothing else:
  {not_found}
- Keep the answer short and clear.
 
Context:
{context}"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{question}"),
])

def get_retriever():
    store = Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(config.CHROMA_DIR),
    )
    return store.as_retriever(search_kwargs={"k": config.TOP_K})

def page_label(doc):
    """Turn the stored 0-based page index into a human page number."""
    if "page" in doc.metadata:
        return f"page {doc.metadata['page'] + 1}"
    return "text file"

def format_context(docs):
    """Number each retrieved chunk so the model can cite it."""
    parts = []

    for i, doc in enumerate(docs, start=1):
        header = f"[{i}] ({doc.metadata.get('source_file')}, {page_label(doc)})"
        parts.append(f"{header}\n{doc.page_content}")
    return "\n\n".join(parts)


def pick_sources(answer, docs):
    """Return the unique (file, page) pairs the answer cited. Fall back to all retrieved chunks."""
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    chosen = [docs[n - 1] for n in sorted(cited) if 1 <= n <= len(docs)] or docs
    sources, seen = [], set()
    for doc in chosen:
        key = (doc.metadata.get("source_file"), page_label(doc))
        if key not in seen:
            seen.add(key)
            sources.append({"file": key[0], "page": key[1]})
    return sources

def invoke_with_retry(chain, inputs, attempts=3, wait=10):
    """Call the chain, and retry if Gemini is busy (503) or briefly rate-limited (429)."""
    for attempt in range(1, attempts + 1):
        try:
            return chain.invoke(inputs)
        except Exception as err:
            message = str(err)
            if "PerDay" in message or "per day" in message:
                raise RuntimeError(
                    "The daily free-tier quota for this model is used up. Wait for the reset "
                    "(midnight Pacific time), change GEMINI_MODEL in .env to another model, "
                    "or enable billing in Google AI Studio."
                ) from err
            temporary = any(code in message for code in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED"))
            if not temporary or attempt == attempts:
                raise
            delay = wait * attempt
            print(f"  Model is busy (attempt {attempt} of {attempts}). Retrying in {delay} seconds ...")
            time.sleep(delay)


class RagAssistant:
    def __init__(self, retriever=None, llm=None):
        self.retriever = retriever or get_retriever()
        self.chain = prompt | (llm or get_llm()) | StrOutputParser()

    def ask(self, question: str) -> dict:
        docs = self.retriever.invoke(question)          # 1. retrieve
        context = format_context(docs)                  # 2. build context
        answer = invoke_with_retry(self.chain, {        # 3. generate
            "context": context,
            "question": question,
            "not_found": config.NOT_FOUND_MESSAGE,
        }).strip()

        if config.NOT_FOUND_MESSAGE in answer:
            return {"answer": config.NOT_FOUND_MESSAGE, "sources": []}
        return {"answer": answer, "sources": pick_sources(answer, docs)}