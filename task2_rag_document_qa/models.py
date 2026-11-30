from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
import config
 
 
def get_embeddings():
    """The model that turns text into vectors (lists of numbers)."""
    return GoogleGenerativeAIEmbeddings(
        model=config.EMBEDDING_MODEL,
        google_api_key=config.API_KEY,
    )
 
 
def get_llm():
    """The chat model that writes the final answer."""
    return ChatGoogleGenerativeAI(
        model=config.CHAT_MODEL,
        google_api_key=config.API_KEY,
    )

