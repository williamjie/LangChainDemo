from examples.real_model_agent.agent import RealModelSingleAgent


def main() -> None:
    agent = RealModelSingleAgent()
    print("真实模型单智能体示例。输入 exit 退出。")
    while True:
        user_input = input("你: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        print(f"Agent: {agent.chat(user_input)}")


if __name__ == "__main__":
    main()

