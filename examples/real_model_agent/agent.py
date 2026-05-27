from __future__ import annotations

import os
from dataclasses import dataclass

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver


@dataclass(frozen=True)
class ChatConfig:
    provider: str
    api_key: str
    model: str
    base_url: str | None


def load_chat_env() -> ChatConfig:
    provider = os.getenv("CHAT_PROVIDER", "openai").strip().lower()

    if provider == "openai":
        return ChatConfig(
            provider="openai",
            api_key=os.environ["OPENAI_API_KEY"],
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            base_url=None,
        )

    if provider == "deepseek":
        return ChatConfig(
            provider="deepseek",
            api_key=os.environ["DEEPSEEK_API_KEY"],
            model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        )

    raise ValueError(f"Unsupported provider: {provider}")


def build_model(
    provider: str,
    api_key: str,
    model: str,
    base_url: str | None,
) -> ChatOpenAI:
    if provider not in {"openai", "deepseek"}:
        raise ValueError(f"Unsupported provider: {provider}")

    kwargs = {
        "api_key": api_key,
        "model": model,
        "temperature": 0,
    }
    if base_url:
        kwargs["base_url"] = base_url

    return ChatOpenAI(**kwargs)


def weather_tool(city: str) -> str:
    """Return a mock weather report for a city."""
    return f"{city}今天天气晴，气温26摄氏度，适合出行。"


def calculator_tool(expression: str) -> str:
    """Evaluate a basic math expression safely."""
    import re

    if not re.fullmatch(r"[0-9+\-*/().\s]+", expression):
        return "表达式不合法。"
    try:
        result = eval(expression, {"__builtins__": {}}, {})
    except Exception:
        return "计算失败。"
    return f"计算结果是 {result}"


class RealModelSingleAgent:
    def __init__(self, thread_id: str = "real-model-thread") -> None:
        self._thread_id = thread_id
        config = load_chat_env()
        model = build_model(
            provider=config.provider,
            api_key=config.api_key,
            model=config.model,
            base_url=config.base_url,
        )
        self._graph = create_agent(
            model=model,
            tools=[weather_tool, calculator_tool],
            system_prompt=(
                "你是一个简洁的中文助手。"
                "必要时使用工具；如果用户在对话里提供过信息，优先利用历史消息回答。"
            ),
            checkpointer=InMemorySaver(),
            name="real_model_single_agent",
        )

    def chat(self, user_input: str) -> str:
        result = self._graph.invoke(
            {"messages": [{"role": "user", "content": user_input}]},
            config={"configurable": {"thread_id": self._thread_id}},
        )
        return str(result["messages"][-1].content)

