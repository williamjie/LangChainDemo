from __future__ import annotations

import re
from typing import Any

from langchain.agents import create_agent
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool, tool
from langgraph.checkpoint.memory import InMemorySaver


@tool
def weather_tool(city: str) -> str:
    """Return a mock weather report for a city."""
    return f"{city}今天天气晴，气温26摄氏度，适合出行。"


@tool
def calculator_tool(expression: str) -> str:
    """Evaluate a basic math expression safely."""
    if not re.fullmatch(r"[0-9+\-*/().\s]+", expression):
        return "表达式不合法。"
    try:
        result = eval(expression, {"__builtins__": {}}, {})
    except Exception:
        return "计算失败。"
    return f"计算结果是 {result}"


class RuleBasedAgentModel(BaseChatModel):
    """A local chat model that can drive LangChain's agent loop without external APIs."""

    tool_names: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "rule-based-agent-model"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"tool_names": self.tool_names}

    def bind_tools(
        self,
        tools: list[dict[str, Any] | type | BaseTool | Any],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable:
        names: list[str] = []
        for item in tools:
            if isinstance(item, BaseTool):
                names.append(item.name)
            elif callable(item):
                names.append(getattr(item, "__name__", "tool"))
        return self.model_copy(update={"tool_names": names})

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        response = self._build_response(messages)
        return ChatResult(generations=[ChatGeneration(message=response)])

    def _build_response(self, messages: list[BaseMessage]) -> AIMessage:
        last_message = messages[-1]

        if isinstance(last_message, ToolMessage):
            return AIMessage(content=str(last_message.content))

        if isinstance(last_message, HumanMessage):
            content = self._message_text(last_message)

            if "天气" in content and "weather_tool" in self.tool_names:
                city = self._extract_city(content) or "上海"
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "weather_tool",
                            "args": {"city": city},
                            "id": "call_weather_1",
                            "type": "tool_call",
                        }
                    ],
                )

            if self._looks_like_math(content) and "calculator_tool" in self.tool_names:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "calculator_tool",
                            "args": {"expression": content},
                            "id": "call_calculator_1",
                            "type": "tool_call",
                        }
                    ],
                )

            if "我叫什么名字" in content or "我的名字" in content:
                name = self._remember_name(messages)
                if name:
                    return AIMessage(content=f"你叫{name}。")
                return AIMessage(content="我还不知道你的名字。")

            if "你好" in content or "您好" in content:
                return AIMessage(content="你好，我是一个用 LangChain 实现的单智能体。")

        return AIMessage(content="我可以陪你聊天，也可以帮你查天气或做简单计算。")

    @staticmethod
    def _message_text(message: BaseMessage) -> str:
        content = message.content
        if isinstance(content, str):
            return content
        return "".join(
            item if isinstance(item, str) else str(item.get("text", ""))
            for item in content
        )

    @staticmethod
    def _extract_city(text: str) -> str | None:
        match = re.search(r"([一-龥]{2,6})(?:今天|现在)?.*天气", text)
        if match:
            return match.group(1)
        return None

    @staticmethod
    def _looks_like_math(text: str) -> bool:
        stripped = text.replace(" ", "")
        return bool(stripped) and bool(re.fullmatch(r"[0-9+\-*/().=]+", stripped))

    @staticmethod
    def _remember_name(messages: list[BaseMessage]) -> str | None:
        for message in reversed(messages):
            if not isinstance(message, HumanMessage):
                continue
            text = RuleBasedAgentModel._message_text(message)
            match = re.search(
                r"我叫([一-龥A-Za-z0-9_]{1,20})(?:[。！，,\s]|$)",
                text,
            )
            if match:
                return match.group(1)
        return None


class DemoSingleAgent:
    """Minimal single-agent wrapper around LangChain's create_agent API."""

    def __init__(self, thread_id: str = "demo-thread") -> None:
        self._thread_id = thread_id
        self._graph = create_agent(
            model=RuleBasedAgentModel(),
            tools=[weather_tool, calculator_tool],
            system_prompt=(
                "你是一个简洁的中文助手。"
                "必要时使用工具；如果用户在对话里提供过信息，优先利用历史消息回答。"
            ),
            checkpointer=InMemorySaver(),
            name="demo_single_agent",
        )

    def chat(self, user_input: str) -> str:
        result = self._graph.invoke(
            {"messages": [{"role": "user", "content": user_input}]},
            config={"configurable": {"thread_id": self._thread_id}},
        )
        for message in reversed(result["messages"]):
            if isinstance(message, AIMessage) and message.content:
                return str(message.content)
        return ""

