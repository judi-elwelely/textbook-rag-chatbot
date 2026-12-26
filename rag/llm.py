"""Step 6: choose the language model. Groq first, then a local Ollama model."""
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel

from . import config


@dataclass
class Provider:
    label: str
    model: BaseChatModel | None  # None = no LLM, sentences are copied from the chapter

    @property
    def is_llm(self) -> bool:
        return self.model is not None


EXTRACTIVE = Provider("no LLM (quotes from the chapter)", None)


def get_provider() -> Provider:
    if config.GROQ_API_KEY:
        from langchain_groq import ChatGroq

        options = {"reasoning_effort": "low"} if "gpt-oss" in config.GROQ_MODEL else {}
        model = ChatGroq(
            model=config.GROQ_MODEL, api_key=config.GROQ_API_KEY,
            temperature=0, max_tokens=1500, timeout=40, max_retries=1, **options,
        )
        return Provider(f"Groq · {config.GROQ_MODEL}", model)
    if config.OLLAMA_MODEL:
        from langchain_ollama import ChatOllama

        model = ChatOllama(
            model=config.OLLAMA_MODEL, base_url=config.OLLAMA_BASE_URL,
            temperature=0, num_ctx=4096, num_predict=500, reasoning=False,
        )
        return Provider(f"Ollama · {config.OLLAMA_MODEL}", model)
    return EXTRACTIVE
