# SOP_agent / On-Call 助手 Web 应用

一个基于 FastAPI 的分阶段 On-Call SOP 检索与问答项目，覆盖：

- Phase 1：关键词搜索
- Phase 2：语义搜索
- Phase 3：On-Call Agent（受控 `readFile` 工具）

## 项目亮点

1. **Phase 2 高召回语义检索链路**

- 使用 Query Expansion（多路扩写）+ HyDE（假设回答检索）
- 混合 Sparse（BM25/TF-IDF）与 Dense（Embedding）多路召回
- 使用 RRF 融合排序
- 对多路 dense 查询做并行向量化检索，降低整体响应耗时

2. **Phase 3 置信度筛选增强准确性**

- 先做系统级候选文档预选（复用 v2 检索能力）
- 在 chunk/doc 级别计算相关性与置信度
- 过滤低置信度文档，仅将高置信度 SOP 送入回答上下文
- 提升工具读取效率与回答相关性

## 技术栈

- Python 3.12+
- FastAPI / Uvicorn
- BeautifulSoup4 + lxml
- scikit-learn / numpy
- httpx
- pytest

## 目录结构

```text
SOP_agent/
  app/
    main.py                  # 应用入口，挂载 /v1 /v2 /v3
    config.py                # 环境变量配置
    models.py                # 公共数据模型
    ingestion/               # HTML 解析与文档加载
    search/                  # 关键词、语义检索与融合排序
    llm/                     # OpenAI-compatible 模型客户端与提示词
    agent/                   # Phase3 Agent、工具与响应模型
    web/                     # /v1 /v2 /v3 页面
  data/                      # SOP HTML 示例文档
  docs/                      # 项目说明与任务材料
  screenshot/                # 页面截图
  tests/                     # Phase1/2/3 测试
  .env.example               # 本地环境变量模板
  requirements.txt
```

## 功能总览

### Phase 1

- 启动自动加载 `data/*.html`
- 清洗 `script/style/noscript/template`
- 关键词检索 API + 页面

### Phase 2

- `GET /v2/search?q=...`
- Query Expansion + HyDE + Sparse/Dense + RRF
- Embedding 缓存，减少重复向量化

### Phase 3

- `GET /v3` 对话页面
- `POST /v3/chat` Agent 问答
- Agent 对外仅使用 `readFile(fname)` 工具
- 返回 `tool_calls`、`used_files`，支持 `debug` 信息

## API 一览

- `GET /v1`：Phase 1 搜索页
- `GET /v1/search?q=`：关键词搜索
- `POST /v1/documents`：动态新增文档
- `GET /v2`：Phase 2 搜索页
- `GET /v2/search?q=`：语义搜索
- `GET /v3`：Phase 3 对话页
- `POST /v3/chat`：On-Call Agent 对话

## 环境变量

复制 `.env.example` 为 `.env`，并填入模型配置：

- `MODEL_API_KEY`
- `MODEL_API_BASE`
- `CHAT_MODEL`
- `EMBEDDING_MODEL`

可选：

- `MODEL_TIMEOUT_SECONDS`
- `SEMANTIC_DEBUG`
- `EMBEDDING_CACHE_PATH`
- `SEMANTIC_INDEX_DIR`
- `AGENT_MAX_STEPS`
- `AGENT_MAX_READ_FILES`
- `AGENT_MODEL_TIMEOUT_SECONDS`
- `AGENT_DEBUG`

## 快速启动

```bash
python -m venv .venv

# Windows
.\\.venv\\Scripts\\activate

pip install -r requirements.txt
pytest
uvicorn app.main:app --reload
```

打开：

- http://127.0.0.1:8000/v1
- http://127.0.0.1:8000/v2
- http://127.0.0.1:8000/v3

## 测试说明

- 默认测试离线可跑（使用 `FakeModelClient`）
- 可选集成测试文件：`tests/test_phase2_integration_optional.py`、`tests/test_phase3_integration_optional.py`
- 运行真实模型联调前，请先配置 `.env`

## 发布说明

- `.env`、`.cache/`、`.venv/`、`__pycache__/` 等本地文件已通过 `.gitignore` 排除。
- 对外发布时只需要提交源码、测试、SOP 示例数据、截图和文档。
- 详细任务拆解保存在 `docs/oncall_assistant_final_guidance.md`。
