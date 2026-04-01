"""
Shared LLM factory.
Reads MODEL_PROVIDER from the environment and returns a configured chat model.
Supports Anthropic (Claude) and OpenAI (GPT-4o).
"""

import os
from dotenv import load_dotenv

load_dotenv()


def get_llm(temperature: float = 0.0):
    """
    Return a LangChain chat model based on MODEL_PROVIDER env var.

    Args:
        temperature: Sampling temperature. 0.0 = deterministic, good for tool-using agents.

    Returns:
        A LangChain BaseChatModel instance (Anthropic or OpenAI).
    """
    provider = os.getenv("MODEL_PROVIDER", "anthropic").lower()

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model="claude-opus-4-6",
            temperature=temperature,
            max_tokens=4096,
        )

    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model="gpt-4o",
            temperature=temperature,
        )

    else:
        raise ValueError(
            f"Unknown MODEL_PROVIDER '{provider}'. Set it to 'anthropic' or 'openai'."
        )
