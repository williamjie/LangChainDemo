# LangChain 单智能体示例集

这个项目包含 4 个可运行示例：

- `src/single_agent`：本地规则模型版，零外部模型依赖，适合学习 `create_agent`
- `examples/real_model_agent`：真实模型版，同时支持 `OpenAI` 和 `DeepSeek`
- `examples/rag_agent`：RAG 单智能体，基于本地知识库检索
- `examples/web_search_agent`：Web 搜索单智能体，默认使用 `Tavily`

## 虚拟环境

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .[dev]
```

后续所有命令都建议使用虚拟环境里的解释器：

```powershell
.\.venv\Scripts\python.exe --version
```

## 基础示例

```powershell
.\.venv\Scripts\python.exe main.py
```

## 真实模型示例

OpenAI:

```powershell
$env:CHAT_PROVIDER="openai"
$env:OPENAI_API_KEY="your-openai-key"
$env:OPENAI_MODEL="gpt-4o-mini"
.\.venv\Scripts\python.exe examples\real_model_agent\main.py
```

DeepSeek:

```powershell
$env:CHAT_PROVIDER="deepseek"
$env:DEEPSEEK_API_KEY="your-deepseek-key"
$env:DEEPSEEK_MODEL="deepseek-chat"
.\.venv\Scripts\python.exe examples\real_model_agent\main.py
```

如果你需要自定义 DeepSeek 接口地址，也可以设置：

```powershell
$env:DEEPSEEK_BASE_URL="https://api.deepseek.com"
```

## RAG 示例

RAG 示例复用同样的模型环境变量：

```powershell
.\.venv\Scripts\python.exe examples\rag_agent\main.py
```

默认知识库文件在 [examples/rag_agent/knowledge.md](E:/company_code/LangChainDemo/examples/rag_agent/knowledge.md:1)。

## Web 搜索示例

除了模型环境变量，还需要 Tavily key：

```powershell
$env:TAVILY_API_KEY="your-tavily-key"
.\.venv\Scripts\python.exe examples\web_search_agent\main.py
```

## 测试

```powershell
.\.venv\Scripts\python.exe -m pytest
```
