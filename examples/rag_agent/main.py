from pathlib import Path

from examples.rag_agent.agent import RagSingleAgent


def main() -> None:
    knowledge_path = Path(__file__).with_name("knowledge.md")
    agent = RagSingleAgent(knowledge_path=knowledge_path)
    print("RAG 单智能体示例。输入 exit 退出。")
    while True:
        user_input = input("你: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        print(f"Agent: {agent.chat(user_input)}")


if __name__ == "__main__":
    main()

