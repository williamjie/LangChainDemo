from __future__ import annotations

from langchain.agents import create_agent
from langchain_tavily import TavilySearch
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver

from examples.real_model_agent.agent import load_chat_env


def build_search_tool_names() -> list[str]:
    return ["tavily_search"]


class WebSearchSingleAgent:
    def __init__(self, thread_id: str = "web-search-thread") -> None:
        self._thread_id = thread_id
        config = load_chat_env()
        model_kwargs = {
            "api_key": config.api_key,
            "model": config.model,
            "temperature": 0,
        }
        if config.base_url:
            model_kwargs["base_url"] = config.base_url
        model = ChatOpenAI(**model_kwargs)
        tavily_tool = TavilySearch()
        self._graph = create_agent(
            model=model,
            tools=[tavily_tool],
            system_prompt=(
                "你是一个能联网搜索的中文助手。"
                "遇到需要实时信息的问题时，先使用 Tavily 搜索再回答。"
            ),
            checkpointer=InMemorySaver(),
            name="web_search_single_agent",
        )

    def chat(self, user_input: str) -> str:
        result = self._graph.invoke(
            {"messages": [{"role": "user", "content": user_input}]},
            config={"configurable": {"thread_id": self._thread_id}},
        )
        return str(result["messages"][-1].content)
