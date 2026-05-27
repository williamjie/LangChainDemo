from single_agent.agent import DemoSingleAgent


def test_agent_handles_plain_conversation_without_tool_use():
    agent = DemoSingleAgent()

    reply = agent.chat("你好")

    assert "你好" in reply


def test_agent_uses_weather_tool_for_weather_requests():
    agent = DemoSingleAgent()

    reply = agent.chat("请告诉我上海今天天气")

    assert "上海" in reply
    assert "晴" in reply


def test_agent_remembers_user_name_across_turns():
    agent = DemoSingleAgent()

    agent.chat("我叫小李")
    reply = agent.chat("我叫什么名字？")

    assert "小李" in reply
