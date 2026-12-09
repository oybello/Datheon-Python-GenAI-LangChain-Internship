# Datheon Python + Generative AI \& LangChain Internship

Projects completed for the Datheon Python + Generative AI \& LangChain internship. Each project solves one task from the 4-week program and lives in its own folder with its own README, setup instructions and tests.

## Projects

|Task|Project|Description|Main tools|Status|
|:-:|-|-|-|:-:|
|1|[task1\_json\_extractor](task1_json_extractor)|Structured LLM prompt pipeline and JSON extractor. Turns unstructured invoice text into strictly validated JSON using few-shot prompts and arithmetic checks.|Python, Google Gemini, Pydantic|Complete|
|2|[task2\_rag\_document\_qa](task2_rag_document_qa)|Document Q\&A assistant using Retrieval-Augmented Generation (RAG). Answers questions only from custom PDFs and cites the source file and page.|Python, LangChain, ChromaDB, Google Gemini|Complete|
| 3 | [task3_multi_tool_agent](task3_multi_tool_agent) | Multi-tool autonomous AI agent. Chooses between web search, a safe calculator and a local file reader to solve compound questions and prints its reasoning chain. | Python, LangChain, Google Gemini, DuckDuckGo | Complete |

Further tasks will be added to this table as they are completed.

## Repository structure

```
Datheon-Python-GenAI-LangChain-Internship/
├── README.md
├── .gitignore
├── task1\_json\_extractor/
│   ├── README.txt
│   └── ...
└── task2\_rag\_document\_qa/
    ├── README.md
    ├── evidence/
    └── ...
```

## Quick start

Each project has its own virtual environment and its own `.env` file. For example, to run Task 2:

```
cd task2\_rag\_document\_qa
python -m venv venv
venv\\Scripts\\activate.bat
pip install -r requirements.txt
```

Then follow the README inside the project folder for the `.env` settings and run commands.

## Notes

* Python 3.12 is recommended.
* API keys are stored in each project's `.env` file, which is never committed to GitHub.
* Every project folder explains its design, models, expected outputs and troubleshooting in its own README.

