# TeleAgent

TeleAgent 是一个本地优先的通信领域科研助手。它能读论文、跑大模型驱动的工具调用循环、基于本地证据+网络搜索回答问题、抓取近期通信新闻，并生成可运行的 Python 复现脚手架。

## 功能特性

- **大模型驱动的 Agent 循环**：DeepSeek 自动判断意图，决定调用哪个工具；不需要工具时直接对话。未配置 API key 时回退到规则路由。
- **流式输出**：Streamlit UI 通过 `LLMClient.chat_stream` 和 `TeleAgent.chat_stream` 实现逐 token 渲染。
- **8 个可调用工具**（见 `teleagent/tools.py`）：
  - `search_recent_ieee_papers` / `search_recent_arxiv_papers` — 检索最近通信论文
  - `search_recent_communication_news` — Reuters / Light Reading / Telecoms.com / 新浪等
  - `analyze_current_paper` — 结构化提取摘要 / 方法 / 实验 / 创新点 / 已有方法对比
  - `generate_reproduction` — 在 `data/generated/` 下生成可运行的 Python 复现脚手架
  - `ask_knowledge_base` — 基于本地论文的带引用问答
  - `web_search` — 通用 Tavily 搜索，覆盖通信领域外 / GitHub / 博客 / 公司动态
  - `fetch_url` — 抓取任意 URL 的正文
- **混合检索**：TF-IDF（含中文 bigram 分词）+ Qwen `text-embedding-v3` 向量（存储在 Chroma），按 `α·lex + (1-α)·cosine` 融合。Embedding / Chroma 不可用时自动降级为纯词法检索。
- **PDF 解析**：PaddleOCR-VL Markdown 提取 → Qwen3.6-Plus 摘要 → 本地 `pymupdf` / `pypdf` 兜底。
- **多会话对话**：持久化历史对话与自动生成的标题，存储在 `data/store/conversations/`。
- **本地优先存储**：论文、新闻、向量、对话全部落盘到 `data/`。

## 快速开始

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app/main.py
```

默认数据目录在 `data/`，可以用 `TELEAGENT_DATA_DIR` 覆盖。

## 环境变量

| 变量 | 用途 | 未设置时的行为 |
|---|---|---|
| `DEEPSEEK_API_KEY` | 对话、意图识别、摘要 | 回退到关键词路由 + 片段拼接回答 |
| `TELEAGENT_DEEPSEEK_MODEL` | DeepSeek 模型名 | 默认 `deepseek-v4-flash` |
| `DASHSCOPE_API_KEY` | Qwen LLM + Qwen 嵌入 + PaddleOCR 调用方 LLM | 向量检索关闭，仅词法 |
| `TELEAGENT_PADDLEOCR_API_URL` | PaddleOCR-VL 任务提交端点 | PDF 解析仅用本地 pymupdf / pypdf |
| `TELEAGENT_PADDLEOCR_API_TOKEN` | PaddleOCR Bearer token | 同上 |
| `TAVILY_API_KEY` | `web_search` 工具 | 工具返回明确的"未配置 key"提示，模型会换路径 |
| `TELEAGENT_QWEN_EMBEDDING_MODEL` | 嵌入模型 | 默认 `text-embedding-v3` |
| `TELEAGENT_HYBRID_LEX_WEIGHT` | 混合检索中词法权重 α | 默认 `0.4` |
| `TELEAGENT_AGENT_MAX_STEPS` | 单次对话最多工具调用步数 | 默认 `4` |
| `TELEAGENT_DATA_DIR` | 数据根目录 | 默认 `./data` |

PowerShell 启动示例（全量配置）：

```powershell
$env:DEEPSEEK_API_KEY="your_deepseek_key"
$env:DASHSCOPE_API_KEY="your_dashscope_key"
$env:TELEAGENT_PADDLEOCR_API_URL="https://paddleocr.aistudio-app.com/api/v2/ocr/jobs"
$env:TELEAGENT_PADDLEOCR_API_TOKEN="your_paddleocr_token"
$env:TAVILY_API_KEY="your_tavily_key"
streamlit run app/main.py
```

> 注意：在 Windows GUI 里设的"用户变量"只对**新打开**的终端生效。改完之后请关掉旧的 PowerShell / VSCode 窗口重新打开。

## 命令行示例

```powershell
python scripts/teleagent_cli.py recent-papers --days 30 --limit 5
python scripts/teleagent_cli.py recent-papers --source arxiv --days 30 --limit 5
python scripts/teleagent_cli.py news
python scripts/teleagent_cli.py ingest --pdf .\paper.pdf
python scripts/teleagent_cli.py ask "这篇论文用了什么信道模型？"
python scripts/teleagent_cli.py reindex      # 为本地全部论文重建向量索引
python scripts/teleagent_cli.py list-papers
```

## Agent 如何决定是否调用工具

当 LLM 可用时，每一条用户消息都会进入 `TeleAgent.chat_stream`（Streamlit）或 `TeleAgent.chat`（CLI / 测试）：

1. 构造中文 system prompt，附带工具选择提示。
2. 把完整的工具 schema 加上最近 12 条历史消息一起发给 DeepSeek。
3. 若回复包含 `tool_calls`：经 `teleagent/tools.py::dispatch` 分派执行每个调用，把 observation 追加到上下文，进入下一轮循环（最多 `TELEAGENT_AGENT_MAX_STEPS` 步；同一工具用相同参数重复调用会被短路）。
4. 若回复是纯文本：流式返回给 UI 然后结束。
5. 任何 LLM 异常都会自动回退到 `_handle_message_rule_based` 的关键词路由。

`web_search` 和 `fetch_url` 通常在以下场景被调用：通信领域之外的实时信息、GitHub 仓库、博客、公司动态，或用户直接给出了 URL。

## 注意事项

- arXiv 检索走公开 API，无需 key。
- IEEE 检索默认抓 Xplore 的公开页面。页面结构变化或访问限制会导致失败，TeleAgent 会明确报告访问/解析错误，而不是悄悄返回 arXiv 结果。
- 新闻抓取依赖公开列表页+详情页。如果详情页正文拿不到，对应条目会被跳过并在摘要里说明。
- PDF 解析会把整篇 PDF 提交给配置好的 PaddleOCR-VL 任务接口，Markdown 保存在 `data/extracted/<paper_id>/paddleocr/`，再用 Qwen3.6-Plus 做摘要。OCR 服务未配置或失败时回退到本地 `pymupdf` / `pypdf`。
- 向量检索在 `DASHSCOPE_API_KEY` 和 `chromadb` 同时具备时自动启用，索引存放在 `data/vector_db/`。本地论文有大改后用 `reindex` 重建。
- 复现脚手架只生成代码，**不会自动执行**；需要自己进入生成目录运行 `python main.py`。

## 运行测试

```powershell
python -m unittest tests.test_tools tests.test_agent tests.test_text_utils tests.test_llm tests.test_summarizer tests.test_topic_classifier tests.test_news tests.test_knowledge_base tests.test_ieee_discovery tests.test_discovery tests.test_pdf_parser tests.test_vector_index tests.test_web_tools
```
