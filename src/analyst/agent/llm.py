"""Pick a free LLM: Groq if GROQ_API_KEY is set, else Google Gemini if GOOGLE_API_KEY is set.

Both have free tiers (no card needed). Model names change often, so they can be overridden in .env:
    GROQ_MODEL=llama-3.3-70b-versatile     GEMINI_MODEL=gemini-3.5-flash-lite
"""
import os

from dotenv import load_dotenv

load_dotenv()

DEFAULT_GROQ = "llama-3.3-70b-versatile"
DEFAULT_GEMINI = "gemini-3.5-flash-lite"


class NoLLMConfigured(RuntimeError):
    pass


def available_provider() -> str | None:
    if os.getenv("GROQ_API_KEY"):
        return "groq"
    if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"):
        return "gemini"
    return None


def get_llm(provider: str | None = None, temperature: float = 0.0):
    provider = provider or available_provider()
    if provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(model=os.getenv("GROQ_MODEL", DEFAULT_GROQ), temperature=temperature, max_retries=2)
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        return ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", DEFAULT_GEMINI), temperature=temperature,
                                      google_api_key=key, max_retries=2)
    raise NoLLMConfigured("No LLM key found. Put GROQ_API_KEY or GOOGLE_API_KEY in a .env file (see .env.example).")
