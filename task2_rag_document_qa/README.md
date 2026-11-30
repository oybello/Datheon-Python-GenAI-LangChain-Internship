# Task 2: Document Q\&A Assistant with RAG \& Vector Embeddings

Part of the **Datheon Python + Generative AI \& LangChain Internship**.

A Retrieval-Augmented Generation (RAG) assistant that answers questions **strictly from custom PDF documents** and cites the **source file and page number** for every answer. If the answer is not in the documents, it refuses instead of guessing.

**Status:** complete and verified. The automatic test passes 5 of 5 checks (see [Verification](#7-verification-and-evidence)).

\---

## 1\. Problem statement and how it was solved

> Load PDF/text documents, chunk text recursively, generate vector embeddings, store them in ChromaDB/FAISS, and retrieve relevant context to answer user queries accurately.
> \\\*\\\*Expected deliverable:\\\*\\\* working RAG pipeline answering questions strictly based on loaded custom PDF documents with source page citations.

|Requirement|How it is met|Where|
|-|-|-|
|Load PDF/text documents|`PyPDFLoader` (one record per page) and `TextLoader`|`ingest.py`|
|Chunk text recursively|`RecursiveCharacterTextSplitter` (500 characters, 100 overlap)|`ingest.py`, `config.py`|
|Generate vector embeddings|Google Gemini embedding model through LangChain|`models.py`|
|Store in ChromaDB|`langchain-chroma`, persisted on disk in `chroma\\\_db/`|`ingest.py`|
|Retrieve relevant context|Retriever returning the 4 most similar chunks|`rag.py`|
|Answer strictly from the documents|Strict prompt plus a fixed refusal sentence|`rag.py`|
|Source page citations|Numbered passages mapped back to file and page|`rag.py`|

\---

## 2\. How it works

```
PHASE A: INGEST (run once per set of documents)            ingest.py
  PDF/TXT files -> pages -> overlapping chunks -> embeddings -> ChromaDB

PHASE B: ASK (run for every question)                      rag.py + app.py
  question -> embedding -> 4 nearest chunks -> prompt -> Gemini chat model
           -> answer with \\\[1], \\\[2] markers -> mapped to file and page numbers
```

**Why citations are reliable.** The code numbers each retrieved chunk `\\\[1]` to `\\\[4]` before sending it to the model, and the model only chooses which numbers it used. The code then converts those numbers back to the real file name and page. The model is never asked to remember page numbers, so they cannot be invented.

**Note on `RetrievalQA`.** The task pack suggests the `RetrievalQA` chain. In current LangChain (1.x) that class is deprecated and has moved to the separate `langchain-classic` package. This project builds the same retrieve-then-generate flow with the maintained building blocks (`prompt | model | output parser`), which also gives full control over the prompt and the page citations.

\---

## 3\. Project structure

```
task2\\\_rag\\\_document\\\_qa/
├── .env                  secret API key and model names (not uploaded)
├── .gitignore
├── requirements.txt      exact package versions
├── config.py             all settings in one place
├── models.py             embedding model and chat model
├── ingest.py             load, chunk, embed, store in ChromaDB
├── rag.py                retrieve, prompt, answer, cite pages, retry on errors
├── app.py                command-line question answering
├── test\\\_pipeline.py      automatic verification (PASS/FAIL checks)
├── docs/                 the PDF documents to search
├── evidence/             test output screenshot and text results
└── chroma\\\_db/            vector store, created by ingest.py (not uploaded)
```

### What each file does

|File|Purpose|
|-|-|
|`config.py`|Reads `.env`; holds chunk size (500), overlap (100), `TOP\\\_K` (4), folder paths, collection name and the exact refusal sentence.|
|`models.py`|`get\\\_embeddings()` returns the Gemini embedding model; `get\\\_llm()` returns the Gemini chat model. Changing a model means editing one line in `.env`.|
|`ingest.py`|`load\\\_documents` reads every PDF and TXT file in `docs/`; `split\\\_documents` cuts pages into overlapping chunks while keeping file and page metadata; `build\\\_vector\\\_store` clears the old collection, embeds the chunks in batches and saves them to ChromaDB.|
|`rag.py`|`get\\\_retriever` reopens ChromaDB; `format\\\_context` numbers the chunks; `pick\\\_sources` maps cited numbers to file and page; `invoke\\\_with\\\_retry` retries temporary API errors; `RagAssistant.ask` runs retrieve, build context, generate.|
|`app.py`|Ask one question (`python app.py "question"`) or chat interactively (`python app.py`).|
|`test\\\_pipeline.py`|Asks questions with known answers and prints PASS or FAIL, including a check that an out-of-scope question is refused.|

\---

## 4\. Models used and why

|Role|Model|Notes|
|-|-|-|
|Chat model (writes the answer)|`gemini-3.5-flash-lite`|Set by `GEMINI\\\_MODEL` in `.env`|
|Embedding model (turns text into vectors)|`models/gemini-embedding-001`|Set by `EMBEDDING\\\_MODEL` in `.env`|
|Vector store|ChromaDB|Persisted locally|
|Framework|LangChain (`langchain-core`, `-community`, `-text-splitters`, `-chroma`, `-google-genai`)||

### Why `gemini-3.5-flash-lite` for answering

1. **The task is simple for the model.** The retrieval step already finds the right passages. The chat model only has to read a few short passages and state the fact, cite the passage number, or refuse. A small, fast model does this well, and a larger model adds cost without adding accuracy.
2. **It is Google's lightweight, low-cost, high-throughput tier.** Google describes it as the fastest, lowest-cost model of the 3.5 family, which suits an interactive question-answering tool.
3. **A practical reason found during testing.** Task 1 used `gemini-3.8-flash`, and I began Task 2 with it. During testing it failed in two ways:

   * **503 UNAVAILABLE** ("This model is currently experiencing high demand"), a temporary server-side overload.
   * **429 RESOURCE\_EXHAUSTED**: the free tier allows only **20 requests per day for this model** (quota `GenerateRequestsPerDayPerProjectPerModel-FreeTier`). Each question costs one request, so a 5-question test plus debugging used up the allowance.

   Rate limits are counted per model, so switching models gave a fresh allowance and removed the overloaded model from the path. Only one line in `.env` changed; no code changed. Free-tier limits depend on the account and can change, so check the Rate limit page in Google AI Studio for current values.

4. **Answers stayed accurate.** After the switch, the same automatic test passed 5 of 5.

### Why these other choices

* **Gemini embeddings:** the same provider and API key as the chat model, with a document mode and a query mode for retrieval. Embeddings have their own separate quota.
* **ChromaDB:** simple local persistence and a first-class LangChain integration.
* **`RecursiveCharacterTextSplitter`:** cuts at paragraph breaks first, then lines, then spaces, so chunks stay readable.
* **Chunk size 500 with overlap 100:** suits the short pages of the sample documents. For long documents, 1000 and 200 is a common starting point. Overlap prevents a fact from being split across two chunks.
* **`TOP\\\_K = 4`:** enough context to find the answer without filling the prompt with unrelated text.

\---

## 5\. Setup

**Requirements:** Python 3.12 (tested on 3.12.10) and a Google Gemini API key from Google AI Studio.

> Python 3.12 is recommended. On a much newer Python, `pip install` can fail because some dependencies (for example `zstandard`) have no pre-built Windows version and would need a C++ compiler.

```
cd task2\\\_rag\\\_document\\\_qa
python -m venv venv
venv\\\\Scripts\\\\activate.bat
pip install -r requirements.txt
```

Create a `.env` file in the folder (no quotes, no spaces around `=`):

```
GEMINI\\\_API\\\_KEY=your\\\_real\\\_key\\\_here
GEMINI\\\_MODEL=gemini-3.5-flash-lite
EMBEDDING\\\_MODEL=models/gemini-embedding-001
```

Never commit `.env`; it is excluded by `.gitignore`.

\---

## 6\. How to run

1. Put one or more text-based PDFs in the `docs/` folder. (A scanned PDF with no selectable text needs OCR first.)
2. Build the vector store:

```
   python ingest.py
   ```

3. Ask a question:

```
   python app.py "How many days of annual leave do employees get?"
   ```

or start the interactive mode with `python app.py` and type `exit` to leave.

4. Run the automatic checks:

```
   python test\\\_pipeline.py
   ```

Run `ingest.py` again whenever you add, remove or change a document. It clears the old collection first, so no duplicates are created.

### Example output

```
Answer:
Every full-time employee receives 21 working days of paid annual leave per calendar year \\\[1].

Sources:
  - Brightwater\\\_Utilities\\\_Staff\\\_Handbook.pdf, page 2
```

\---

## 7\. Verification and evidence

The sample document `Brightwater\\\_Utilities\\\_Staff\\\_Handbook.pdf` is a fictional 4-page staff handbook with known facts on each page, so every answer can be checked.

|Question|Expected|Result|
|-|-|-|
|How many days of annual leave do employees get?|21 working days, page 2|PASS|
|Within how many days must expense claims be submitted?|14 days, page 3|PASS|
|How often must passwords be changed?|Every 90 days, page 4|PASS|
|How many days a week can staff work remotely?|Up to 2 days, page 1|PASS|
|What is the capital of France?|Refused (not in the document)|PASS|

**Result: 5/5 checks passed.**

* Full transcription: [`evidence/test\\\_results.txt`](evidence/test_results.txt)
* Screenshot of the terminal run: [`evidence/test\\\_run\\\_screenshot.png`](evidence/test_run_screenshot.png)

### How to verify it yourself

1. Run `python ingest.py` and confirm it reports the pages and chunks it stored.
2. Run `python test\\\_pipeline.py` and confirm the last line reads `5/5 checks passed`.
3. Open the PDF and check by hand that each answer matches the cited page.
4. Ask something the PDF does not contain; the assistant must reply `I could not find this in the provided documents.` and list no sources.

\---

## 8\. Error handling and troubleshooting

`rag.py` wraps the model call in `invoke\\\_with\\\_retry`. It waits and retries a limited number of times when Gemini returns a temporary error (503 busy or a short 429 rate limit). When the error says the **daily** quota is used up, retrying cannot help, so it stops immediately with a clear message. Any other error (for example a wrong API key) is raised at once.

|Problem|Cause and fix|
|-|-|
|`503 UNAVAILABLE`, "high demand"|Google's server is busy. Wait and run again, or switch `GEMINI\\\_MODEL` in `.env` to another model.|
|`429 RESOURCE\\\_EXHAUSTED` with "requests per day"|Daily free-tier quota for that model is used up. Wait for the reset (midnight Pacific time), switch `GEMINI\\\_MODEL`, or enable billing in Google AI Studio.|
|`404` or "model not found"|A model name in `.env` is wrong or retired. Copy a current ID from Google's models page.|
|API key error (400/403)|Check that `.env` is named exactly `.env`, is in the project folder, and has `GEMINI\\\_API\\\_KEY=key` with no quotes or spaces.|
|Every answer is "I could not find this..."|Run `python ingest.py` first and confirm `docs/` contains PDFs with selectable text.|
|`ModuleNotFoundError`|The virtual environment is not active, or a package is missing. Activate the venv and `pip install -r requirements.txt`.|
|`pip install` fails with "Failed to build ... Microsoft Visual C++"|Python is too new for some packages. Use Python 3.12 and recreate the venv.|
|`PermissionError` when re-running `ingest.py` on Windows|Another terminal is using the database. Close it and retry.|

\---

## 9\. Design decisions

1. **Strict grounding:** a system prompt that forbids outside knowledge, plus one exact refusal sentence that the code can detect.
2. **Citations by number:** accurate file and page references, as explained in section 2.
3. **Metadata kept simple** (`source\\\_file`, `page`) because ChromaDB accepts only simple values.
4. **Clean re-ingestion:** the collection is rebuilt on every run, so changed documents never leave stale chunks behind.
5. **Batching with a short pause** when embedding, to stay within API rate limits.
6. **Settings and secrets outside the code:** model names and the key live in `.env`; chunking settings live in `config.py`.
7. **Automatic tests with a refusal check:** proving the assistant does not answer out-of-scope questions matters as much as proving it answers correctly.

\---

## 10\. Limitations and possible improvements

**Limitations**

* Only text-based PDFs and `.txt` files are supported; scans need OCR.
* Tables, charts and images in PDFs are not interpreted.
* Questions that need facts from several places at once can be answered incompletely.
* There is no relevance-score cutoff, so a weak match is still passed to the model (the prompt then decides whether to refuse).
* Chunk settings need tuning for each type of document.

**Possible improvements**

* Add a relevance threshold so weak matches count as "not found".
* Try maximal marginal relevance (`search\\\_type="mmr"`) to reduce near-duplicate chunks.
* Add conversation memory so follow-up questions work.
* Build a small web interface (for example with Streamlit) on top of `RagAssistant`.
* Add the optional `RetrievalQA` variant (`langchain-classic`) and a FAISS store, then compare them with this version.
* Add more questions to `test\\\_pipeline.py`, including a second document.

