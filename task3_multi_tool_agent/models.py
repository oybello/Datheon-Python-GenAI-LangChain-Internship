from langchain_google_genai import ChatGoogleGenerativeAI
import config
 
 
def get_llm():
    """The Gemini chat model that decides which tool to use and writes the final answer."""
    return ChatGoogleGenerativeAI(
        model=config.CHAT_MODEL,
        google_api_key=config.API_KEY,
    )

