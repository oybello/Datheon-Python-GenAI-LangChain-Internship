import time
from pathlib import Path
 
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
 
import config
from models import get_embeddings

def load_documents(docs_dir: Path):
    """Load every PDF and TXT file in docs_dir. PDFs are loaded one Document per page."""
    documents = []
    for path in sorted(docs_dir.glob("*")):
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            pages = PyPDFLoader(str(path)).load()
        elif suffix == ".txt":
            pages = TextLoader(str(path), encoding="utf-8").load()
        else:
            continue
 
        for page in pages:
            # Keep only simple metadata that the vector store accepts.
            clean = {"source_file": path.name}
            if "page" in page.metadata:
                clean["page"] = int(page.metadata["page"])  # 0-based page index
            page.metadata = clean
        print(f"  Loaded {path.name}: {len(pages)} page(s)")
        documents.extend(pages)
    return documents
 
 
def split_documents(documents):
    """Cut pages into overlapping chunks, trying paragraph breaks first."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(documents)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
    return chunks
 
 
def build_vector_store(chunks, embeddings, batch_size=50):
    """Embed the chunks and save them in a fresh ChromaDB collection."""
    store = Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(config.CHROMA_DIR),
    )
    store.delete_collection()  # start clean so re-running never creates duplicates
    store = Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(config.CHROMA_DIR),
    )

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        store.add_documents(batch)
        print(f"  Embedded chunks {start + 1} to {start + len(batch)}")
        time.sleep(1)  # be gentle with the API rate limit
    return store
 
 
def main():
    print("Step 1: loading documents ...")
    documents = load_documents(config.DOCS_DIR)

    if not documents:
        print(f"No PDF or TXT files found in {config.DOCS_DIR}. Add some and run again.")

        return
    
    print("Step 2: splitting into chunks ...")
    chunks = split_documents(documents)
    print(f"  {len(documents)} page(s) became {len(chunks)} chunk(s)")
 
    print("Step 3: embedding and storing in ChromaDB ...")
    build_vector_store(chunks, get_embeddings())
    print(f"Done. Vector store saved in: {config.CHROMA_DIR}")
    

if __name__ == "__main__":
    main()





