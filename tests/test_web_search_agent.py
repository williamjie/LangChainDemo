from examples.web_search_agent.agent import build_search_tool_names


def test_web_search_agent_exposes_tavily_tool():
    names = build_search_tool_names()

    assert "tavily_search_results_json" in names
