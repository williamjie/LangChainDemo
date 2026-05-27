from __future__ import annotations

from pathlib import Path

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import InMemoryVectorStore
from langgraph.checkpoint.memory import InMemorySaver

from examples.rag_agent.rag import load_documents, split_documents
from examples.real_model_agent.agent import load_chat_env


def build_vector_store(knowledge_path: str | Path) -> InMemoryVectorStore:
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = InMemoryVectorStore(embedding=embeddings)
    chunks = split_documents(load_documents(knowledge_path))
    vector_store.add_documents(chunks)
    return vector_store


class RagSingleAgent:
    def __init__(self, knowledge_path: str | Path, thread_id: str = "rag-thread") -> None:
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
        vector_store = build_vector_store(knowledge_path)
        retriever = vector_store.as_retriever(search_kwargs={"k": 4})

        @tool
        def search_knowledge_base(query: str) -> str:
            """Search the local knowledge base and return relevant passages."""
            docs = retriever.invoke(query)
            return "\n\n".join(doc.page_content for doc in docs)

        self._graph = create_agent(
            model=model,
            tools=[search_knowledge_base],
            system_prompt=(
                "你是一个基于本地知识库回答问题的中文助手。"
                "如果问题依赖知识库内容，先调用 search_knowledge_base 再回答。"
            ),
            checkpointer=InMemorySaver(),
            name="rag_single_agent",
        )

    def chat(self, user_input: str) -> str:
        result = self._graph.invoke(
            {"messages": [{"role": "user", "content": user_input}]},
            config={"configurable": {"thread_id": self._thread_id}},
        )
        return str(result["messages"][-1].content)

