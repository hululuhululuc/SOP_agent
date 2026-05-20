# On-Call 助手项目最终实现指导

## 0. 项目目标与 README 对齐结论

本项目目标是实现一个 On-Call 助手 Web 应用。数据源为 `data/` 目录下的部门 SOP HTML 文档。项目必须提供 HTTP API 和前端页面，并按 README 要求拆成三个独立路由前缀：

- `/v1`：关键词搜索引擎。
- `/v2`：语义搜索。
- `/v3`：On-Call 助手 Agent。

最终实现方案与 README 不存在根本冲突，但有两个必须收口的实现边界：

1. **v3 Agent 只能拥有一个工具：`readFile(fname: string) -> string`。** 不能把 `search()`、`listDir()`、`glob()`、`writeFile()` 暴露为 Agent 工具。v3 可以在应用层预检索候选文件，但这属于服务端编排逻辑，不属于 Agent 可调用工具，也不应在工具调用轨迹中展示为 Agent 工具。
2. **`GET /v1/search?q=&` 必须特殊处理。** 在标准 HTTP 查询字符串中，裸 `&` 会被当成参数分隔符，FastAPI/Starlette 可能把 `q=&` 解析成空字符串。因此实现时必须同时支持 `q=%26` 和原始 query string 中出现 `q=&` 的情况，把它解释为查询字符 `&`。

其余方案均与 README 一致：

- `/v1/documents` 接收 HTML 并返回文档标题。
- `/v1/search` 返回关键词检索结果。
- `/v2/search` 返回语义检索结果，查询词不必精确出现在文档中。
- `/v3` 提供对话界面。
- v3 自定义 `POST /v3/chat` 作为对话 API。
- 前端只需最小可用页面，不需要复杂 UI。

---

## 1. 技术栈

推荐使用 Python + FastAPI。

### 后端依赖

```txt
fastapi
uvicorn[standard]
pydantic
beautifulsoup4
lxml
rank-bm25
scikit-learn
numpy
httpx
python-dotenv
jinja2
pytest
pytest-asyncio
```

### 可选依赖

```txt
openai
sentence-transformers
faiss-cpu
```

若希望减少外部依赖，可用 `TfidfVectorizer` 或本地 embedding fallback；但最终方案中应保留 LLM adapter，以满足 v2/v3 引入大模型的设计目标。

---

## 2. 推荐目录结构

```txt
oncall-assistant/
  app/
    __init__.py
    main.py
    config.py
    models.py

    ingestion/
      __init__.py
      html_parser.py
      document_store.py
      chunker.py
      audit.py

    search/
      __init__.py
      keyword_search.py
      bm25_index.py
      embedding_index.py
      query_expansion.py
      hyde.py
      hybrid_retriever.py
      reranker.py

    agent/
      __init__.py
      tools.py
      oncall_agent.py
      prompts.py

    web/
      __init__.py
      pages.py
      templates/
        v1.html
        v2.html
        v3.html

  data/
    sop-001.html
    sop-002.html
    ...

  tests/
    test_ingestion.py
    test_v1_search.py
    test_v2_search.py
    test_v3_agent.py
    test_tool_security.py

  README.md
  requirements.txt
  .env.example
```

---

## 3. 核心数据结构

### 3.1 Document

```python
from pydantic import BaseModel, Field
from typing import Literal

class ParsedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    fname: str
    title: str
    department: str | None = None
    h2: str | None = None
    h3: str | None = None
    chunk_type: Literal["doc_summary", "section", "scenario", "footer", "fallback"]
    text: str
    search_text: str
    order: int

class ParsedDocument(BaseModel):
    doc_id: str
    fname: str | None = None
    title: str
    department: str | None = None
    doc_no: str | None = None
    version: str | None = None
    updated_at: str | None = None
    scope: str | None = None
    raw_html: str
    clean_text: str
    chunks: list[ParsedChunk] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
```

### 3.2 Search Result

```python
class SearchResult(BaseModel):
    id: str
    title: str
    snippet: str
    score: float
```

---

## 4. 文档载入与解析方案

### 4.1 设计原则

不要直接对原始 HTML 搜索。必须先进行结构化清洗和解析。

解析顺序：

```txt
raw HTML
  -> lxml 容错解析
  -> 删除 script/style/noscript/template
  -> HTML 实体解码
  -> Unicode NFKC 规范化
  -> 提取 metadata
  -> 选择内容根节点
  -> 按 h2/h3 切 section/scenario chunk
  -> 长文本 fallback 切分
  -> 生成 doc_summary chunk
  -> 写入索引
```

### 4.2 使用 lxml 作为 BeautifulSoup parser

必须使用：

```python
soup = BeautifulSoup(raw_html, "lxml")
```

不要优先使用：

```python
BeautifulSoup(raw_html, "html.parser")
```

原因：demo 中存在不完全闭合的 HTML，例如 `sop-004.html`，如果使用默认 parser，`h2/h3/p` 可能产生嵌套污染，导致标题提取错误。

### 4.3 删除非正文节点

```python
for tag in soup(["script", "style", "noscript", "template"]):
    tag.decompose()
```

这一步必须在任何正文提取之前完成。

目的：

- 保证 `/v1/search?q=replication` 不会命中 script 标签里的内容。
- 防止 CSS、JS 函数名、变量名污染 v2 embedding。
- 防止 Agent 回答时引用脚本内容。

### 4.4 文本规范化

```python
import html
import re
import unicodedata


def normalize_text(text: str) -> str:
    text = html.unescape(text or "")
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
```

必须覆盖以下情况：

```txt
On&#45;Call -> On-Call
SOP&#45;003 -> SOP-003
&#12289; -> 、
&#65306; -> ：
&amp; -> &
&vert; -> |
&period; -> .
&colon; -> :
&commat; -> @
```

### 4.5 内容根节点 fallback

不能只依赖 `<main>`。

```python
def select_content_root(soup):
    return (
        soup.find("main")
        or soup.select_one("article.sop-document")
        or soup.select_one("article.main-content")
        or soup.find("article")
        or soup.body
        or soup
    )
```

原因：部分 SOP 使用深层 `article/section/div` 嵌套，而不是直接使用 `main`。

### 4.6 标题自身文本提取

坏 HTML 下不要直接使用 `tag.get_text()` 作为标题。

```python
from bs4 import NavigableString


def heading_own_text(tag) -> str:
    parts = []
    for child in tag.children:
        if isinstance(child, NavigableString):
            parts.append(str(child))
        else:
            break
    text = normalize_text(" ".join(parts))
    if text:
        return text
    return normalize_text(tag.get_text(" ", strip=True))
```

这样可以避免 `<h2>` 未闭合时吞掉后续正文。

### 4.7 Metadata 提取

从 `title/h1/header p` 中提取：

```txt
title
文档编号
版本
最后更新
适用范围
department
```

推荐规则：

```python
DOC_META_RE = re.compile(
    r"文档编号[:：]\s*(?P<doc_no>SOP[-－]?\d+)\s*[|｜]\s*"
    r"版本[:：]\s*(?P<version>v?[\d.]+)\s*[|｜]\s*"
    r"最后更新[:：]\s*(?P<updated_at>\d{4}-\d{2}-\d{2})"
)
```

`department` 可从标题中抽取：

```txt
后端服务 On-Call SOP -> 后端服务
数据库DBA On-Call SOP -> 数据库DBA
网络&CDN On-Call SOP -> 网络&CDN
```

---

## 5. Chunk 生成策略

### 5.1 Chunk 类型

每篇文档生成：

1. `doc_summary` chunk：文档级粗召回。
2. `section` chunk：无 h3 子场景的 h2 章节。
3. `scenario` chunk：h3 场景。
4. `footer` chunk：可选，用于联系人信息。
5. `fallback` chunk：结构异常时兜底。

### 5.2 h2/h3 切分

目标结构：

```txt
一、值班职责 -> section chunk
二、监控指标 -> section chunk
三、常见故障处理
  场景一 -> scenario chunk
  场景二 -> scenario chunk
  ...
四、升级流程 -> section chunk
五、禁止操作 -> section chunk
六、工具与命令参考 -> section chunk
```

每个 chunk 的 `search_text` 应包含上下文：

```txt
[文档] {title}
[部门] {department}
[章节] {h2}
[场景] {h3}
[正文] {text}
```

### 5.3 长文本 fallback

若某个 section 超过 1000～1200 中文字符，再按段落切分，保留 overlap。

推荐参数：

```txt
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
```

但固定长度切分只能作为 fallback，不能替代 h2/h3 语义切分。

---

## 6. DocumentStore 与索引生命周期

### 6.1 启动加载

服务启动时：

```txt
load data/*.html
  -> parse each file
  -> store raw_html and parsed document
  -> rebuild v1 keyword index
  -> rebuild v2 BM25/embedding index
```

### 6.2 POST /v1/documents

请求：

```json
{ "id": "sop-001", "html": "<html>...</html>" }
```

处理：

```txt
parse html
store document
assign fname = id + ".html" when not provided
rebuild indexes
return 201 { id, title }
```

注意：该 API 是文档导入 API，不是 Agent 工具。

---

## 7. Phase 1：关键词搜索

### 7.1 必须实现的 API

```txt
POST /v1/documents
GET /v1/search?q={query}
GET /v1
```

### 7.2 搜索对象

只搜索：

```txt
parsed.clean_text
parsed.chunks[*].search_text
```

禁止搜索：

```txt
raw_html
script/style/template 内容
```

### 7.3 查询处理

需要大小写归一，但不要破坏中文。

```python
def normalize_query(q: str) -> str:
    return normalize_text(q).strip()
```

特殊处理 `q=&`：

```python
from urllib.parse import parse_qs


def extract_query(request) -> str:
    raw = request.scope.get("query_string", b"").decode("utf-8", errors="ignore")
    # README 明确验证 GET /v1/search?q=&，需兼容裸 &。
    if raw == "q=&" or raw.startswith("q=&&"):
        return "&"
    q = request.query_params.get("q", "")
    if q == "" and "q=%26" in raw.lower():
        return "&"
    return q
```

更稳妥的实现：优先支持 `q=%26`，同时兼容 README 中的裸 `q=&`。

### 7.4 排序策略

按 document 聚合：

```txt
title 命中：+5
h2/h3 命中：+3
正文命中次数：+1 each
完全大小写命中：+0.5
```

返回最相关 chunk 作为 snippet。

### 7.5 验收用例

必须通过：

```txt
GET /v1/search?q=OOM          -> sop-001
GET /v1/search?q=故障         -> 多个 SOP
GET /v1/search?q=replication  -> []
GET /v1/search?q=CDN          -> sop-003, sop-010
GET /v1/search?q=%26          -> 包含 & 的文档
GET /v1/search?q=&            -> 兼容处理为 &
```

---

## 8. Phase 2：LLM 增强语义搜索

### 8.1 必须实现的 API

```txt
GET /v2/search?q={query}
GET /v2
```

### 8.2 v2 定位

v2 是语义检索，不是问答。大模型服务于检索，不直接生成最终答案。

v2 流程：

```txt
user query
  -> Query Expansion
  -> HyDE hypothetical answer
  -> multi-route retrieval
  -> RRF fusion
  -> document aggregation
  -> optional rerank
  -> return search results
```

### 8.3 Query Expansion

输入用户 query，输出多种检索表达。

示例：

```json
{
  "expanded_queries": [
    "服务器宕机 服务不可用 怎么处理",
    "后端服务超时 请求失败 故障排查",
    "Kubernetes 或基础设施故障导致服务不可用",
    "线上服务 P0 P1 故障响应流程"
  ]
}
```

约束：

- 不写固定语义别名字典作为主逻辑。
- 可以保留极少量 domain hints，但不能靠 hard-code 通过 demo。
- 输出必须 JSON 解析，失败时 fallback 到原始 query。

### 8.4 HyDE

HyDE 生成一段“可能出现在 SOP 中的处理说明”，不是最终回答。

示例：

```txt
如果线上服务不可用，应先确认影响范围，检查监控告警、服务实例状态、Kubernetes 集群、网关、数据库和缓存依赖，并根据故障等级启动升级流程。
```

用 HyDE 文本做 embedding 检索。

### 8.5 多路召回

至少实现：

```txt
BM25(original query)
BM25(expanded queries)
Dense(original query)
Dense(expanded queries)
Dense(HyDE text)
```

若暂时不接外部 embedding，可用 TF-IDF char n-gram 作为 dense-like fallback，但架构上保留 embedding adapter。

### 8.6 RRF 融合

使用 Reciprocal Rank Fusion：

```txt
score = sum(1 / (60 + rank_i))
```

不要直接线性加 BM25 分数和 embedding 分数。

### 8.7 文档聚合

检索单位是 chunk，返回单位是 document。

```txt
same doc_id chunks
  -> max chunk score
  -> matched chunk count bonus
  -> best chunk snippet
```

返回格式必须兼容 README：

```json
{
  "query": "服务器挂了",
  "results": [
    {
      "id": "sop-001",
      "title": "后端服务 On-Call SOP",
      "snippet": "...",
      "score": 0.91
    }
  ]
}
```

可选 debug 信息只能在 `debug=true` 时返回，避免破坏基础接口。

### 8.8 v2 验收用例

```txt
GET /v2/search?q=服务器挂了
  -> sop-001 和 sop-004 靠前

GET /v2/search?q=黑客攻击
  -> sop-005 靠前

GET /v2/search?q=机器学习模型出问题
  -> sop-008 靠前
```

---

## 9. Phase 3：On-Call 助手 Agent

### 9.1 必须实现

```txt
GET /v3
POST /v3/chat
```

README 只强制 `GET /v3`，对 API 设计不限定。因此 `POST /v3/chat` 是推荐实现。

### 9.2 工具边界

Agent 只能拥有一个工具：

```python
readFile(fname: str) -> str
```

禁止暴露：

```txt
search
listDir
glob
writeFile
shell
http request
database query
```

### 9.3 readFile 安全实现

```python
from pathlib import Path

class ReadFileTool:
    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir).resolve()

    def __call__(self, fname: str) -> str:
        if not fname or fname.strip() != fname:
            raise ValueError("Invalid filename")
        if "/" in fname or "\\" in fname:
            raise ValueError("Only filename is allowed")
        if "*" in fname or "?" in fname or "[" in fname or "]" in fname:
            raise ValueError("Wildcard is not allowed")
        if fname.startswith("."):
            raise ValueError("Hidden or parent paths are not allowed")

        path = (self.data_dir / fname).resolve()
        if self.data_dir not in path.parents and path != self.data_dir:
            raise ValueError("Path traversal is not allowed")
        if not path.is_file():
            raise FileNotFoundError(fname)
        return path.read_text(encoding="utf-8")
```

必须测试拒绝：

```txt
../secret.txt
/sop-001.html
data/sop-001.html
*.html
sop-00?.html
.hidden
```

### 9.4 v3 服务端编排

v3 可以复用 v2 检索做候选预选，但这不是 Agent 工具。

流程：

```txt
user message
  -> server-side v2 hybrid preselect top candidate files
  -> construct agent context with candidate filenames and brief snippets
  -> LLM decides which candidate file(s) to read
  -> execute readFile(fname)
  -> parse returned HTML with same robust parser
  -> provide relevant sections to LLM
  -> generate final answer
  -> return answer + readFile tool call trace
```

### 9.5 工具调用轨迹

响应示例：

```json
{
  "session_id": "...",
  "message": "服务 OOM 了怎么办？",
  "tool_calls": [
    {
      "tool": "readFile",
      "args": { "fname": "sop-001.html" },
      "status": "success"
    }
  ],
  "answer": "根据 sop-001.html，建议按以下步骤处理：..."
}
```

前端必须展示 `readFile(...)` 调用过程。

### 9.6 Agent Prompt 要点

System prompt 必须包含：

```txt
You are an On-Call assistant.
You can only use one tool: readFile(fname).
You must not invent SOP content.
You must call readFile before giving operational steps.
You can only read concrete filenames from the candidate file list or known data filenames.
You must not ask to list directories.
You must not use wildcard filenames.
For incident-level or P0 questions, inspect multiple relevant SOP files when needed.
Always mention which SOP file(s) were used.
```

### 9.7 v3 验收用例

```txt
"数据库主从延迟超过30秒怎么处理？"
  -> tool_calls contains readFile("sop-002.html")
  -> answer contains 主从延迟/复制状态/升级或处理步骤

"服务 OOM 了怎么办？"
  -> readFile("sop-001.html")
  -> answer contains OutOfMemoryError/JVM/堆转储/回滚/扩容

"P0 故障的响应流程是什么？"
  -> reads multiple relevant SOPs when appropriate
  -> answer synthesizes escalation process

"怀疑有人入侵了系统"
  -> readFile("sop-005.html")
  -> answer contains 安全事件/入侵/证据保全/升级流程

"推荐结果质量下降了"
  -> readFile("sop-008.html")
  -> answer contains 模型效果下降/AB实验/特征/回滚
```

---

## 10. 前端页面要求

README 对前端不做复杂要求，因此实现最小可用页面即可。

### `/v1`

- 输入框。
- 搜索按钮。
- 结果列表。
- 调用 `/v1/search?q=...`。

### `/v2`

- 输入框。
- 搜索按钮。
- 结果列表。
- 可选 debug toggle。
- 调用 `/v2/search?q=...`。

### `/v3`

- 消息输入框。
- 对话历史。
- Agent answer 区域。
- Tool calls 区域，明确显示：

```txt
readFile("sop-002.html") -> success
```

---

## 11. LLM Adapter 设计

### 11.1 统一接口

```python
class LLMClient:
    async def generate_json(self, prompt: str, schema: dict) -> dict: ...
    async def generate_text(self, prompt: str) -> str: ...
```

### 11.2 Provider

支持：

```txt
OPENAI-compatible API
local mock provider for tests
fallback provider
```

配置：

```env
LLM_PROVIDER=openai
OPENAI_API_KEY=...
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4o-mini
EMBEDDING_PROVIDER=local_tfidf
```

### 11.3 超时与 fallback

所有 LLM 调用必须有：

```txt
timeout
JSON parse retry
fallback to original query
cache
```

如果 Query Expansion 或 HyDE 失败，v2 仍必须返回结果，不能 500。

---

## 12. 缓存设计

建议缓存：

```txt
parsed documents by html_hash
query expansion by sha256(query)
hyde by sha256(query)
embedding by sha256(text)
```

可以先用内存缓存，后续再换 SQLite/Redis。

---

## 13. 分阶段实施计划

### Stage 0：项目骨架与依赖

目标：

- FastAPI 项目可启动。
- 三个页面路由存在：`/v1`、`/v2`、`/v3`。
- 健康检查路由存在：`/health`。

验收：

```bash
uvicorn app.main:app --reload
curl http://127.0.0.1:8000/health
```

---

### Stage 1：鲁棒 HTML Ingestion

目标：

- 加载 `data/*.html`。
- 使用 `lxml` 解析。
- 删除 script/style/noscript/template。
- 实体解码和 NFKC 规范化。
- 支持 `main/article/body` fallback。
- 生成 `ParsedDocument` 和 `ParsedChunk`。
- 输出 warnings/audit。

验收：

```txt
sop-004.html 能解析出 SRE 标题、h2、h3。
sop-005.html 在没有 main 的情况下也能解析出安全场景。
sop-003/sop-010 的实体编码被正确解码。
sop-002/sop-006/sop-008/sop-009 的 script/style 不进入 clean_text。
```

---

### Stage 2：Phase 1 `/v1` 关键词搜索

目标：

- 实现 `POST /v1/documents`。
- 实现 `GET /v1/search`。
- 实现 `/v1` 页面。
- snippet 来自最佳 chunk。

验收：

```bash
curl 'http://127.0.0.1:8000/v1/search?q=OOM'
curl 'http://127.0.0.1:8000/v1/search?q=故障'
curl 'http://127.0.0.1:8000/v1/search?q=replication'
curl 'http://127.0.0.1:8000/v1/search?q=CDN'
curl 'http://127.0.0.1:8000/v1/search?q=%26'
```

---

### Stage 3：Phase 2 `/v2` LLM 增强语义搜索

目标：

- 实现 Query Expansion。
- 实现 HyDE。
- 实现 BM25 + embedding/TF-IDF 召回。
- 实现 RRF 融合。
- 实现 document aggregation。
- 实现 `/v2` 页面。

验收：

```bash
curl 'http://127.0.0.1:8000/v2/search?q=服务器挂了'
curl 'http://127.0.0.1:8000/v2/search?q=黑客攻击'
curl 'http://127.0.0.1:8000/v2/search?q=机器学习模型出问题'
```

期望：

```txt
服务器挂了 -> sop-001 和 sop-004 靠前
黑客攻击 -> sop-005 靠前
机器学习模型出问题 -> sop-008 靠前
```

---

### Stage 4：Phase 3 readFile-only Agent

目标：

- 实现安全受限 `readFile(fname)`。
- 实现 server-side candidate preselection。
- 实现 LLM tool planning。
- 实现 tool call trace。
- 实现回答生成。
- 实现 `/v3` 页面和 `POST /v3/chat`。

验收：

```bash
curl -X POST http://127.0.0.1:8000/v3/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"服务 OOM 了怎么办？"}'
```

必须看到：

```json
"tool_calls": [{"tool":"readFile", "args":{"fname":"sop-001.html"}}]
```

---

### Stage 5：测试与评分用例固化

目标：

- 写 pytest。
- 覆盖 README 所有验证项。
- 覆盖 HTML 解析异常。
- 覆盖 readFile 安全。
- 覆盖 Agent 工具调用轨迹。

测试文件：

```txt
tests/test_ingestion.py
tests/test_v1_search.py
tests/test_v2_search.py
tests/test_v3_agent.py
tests/test_tool_security.py
```

---

### Stage 6：工程收尾

目标：

- 写 README 运行说明。
- 写 `.env.example`。
- 提供启动命令。
- 前端页面最小美化。
- 增加 `/debug/ingestion` 可选接口，便于查看每篇文档 chunks 和 warnings。该接口不属于 README 必需项，可在开发阶段使用。

---

## 14. 必须避免的实现错误

1. 不要搜索原始 HTML。
2. 不要让 script/style 进入索引。
3. 不要把 v2 设计成固定同义词字典。
4. 不要让 v3 Agent 调用 `search()` 工具。
5. 不要实现 Agent `writeFile()` 工具。
6. 不要让 Agent 列目录或 glob。
7. 不要让 `/v2/search` 返回问答式答案。
8. 不要让 debug 字段默认破坏 README 的基础响应格式。
9. 不要只用 `main` 作为内容根节点。
10. 不要用 `html.parser` 作为唯一 parser。
11. 不要忽略 `q=&` 的特殊解析问题。

---

## 15. 最终实现定位

最终项目应定位为：

```txt
v1: Robust HTML cleaning + deterministic keyword search
v2: LLM-enhanced hybrid semantic retrieval using Query Expansion + HyDE
v3: Retrieval-guided, readFile-only On-Call Agent with visible tool traces
```

整体实现不需要过度复杂，但必须做到三点：

1. **解析稳**：坏 HTML、实体编码、script/style 噪声都能处理。
2. **检索稳**：v1 精确，v2 语义鲁棒，不靠写死 demo 字典。
3. **Agent 边界稳**：v3 只有 `readFile` 一个工具，且工具调用过程可见。
