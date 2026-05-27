# LangChain 单智能体示例

这是一个基于 LangChain v1 `create_agent` 的最小单智能体项目，使用 Python 实现。

特性：

- 单智能体对话入口
- 本地工具调用
- 多轮会话记忆
- 可直接运行的命令行示例
- 不依赖外部模型 API，方便本地学习和调试

## 安装

```bash
python -m pip install -e .[dev]
```

## 运行

```bash
python main.py
```

示例输入：

- `你好`
- `请告诉我上海今天天气`
- `1 + 2 * 3`
- `我叫小李`
- `我叫什么名字？`

## 测试

```bash
python -m pytest tests/test_agent.py
```

## 项目结构

- `src/single_agent/agent.py`：单智能体实现
- `tests/test_agent.py`：基础行为测试
- `main.py`：命令行入口

## 替换成真实大模型

当前示例为了保证开箱即用，默认使用本地规则模型驱动 LangChain agent 循环。

如果你要接入真实模型，可以把 `DemoSingleAgent` 里的：

```python
model=RuleBasedAgentModel()
```

替换为 LangChain 支持的真实聊天模型，例如 OpenAI 模型实例；其余 `create_agent(...)`、工具和会话记忆结构可以保留。
