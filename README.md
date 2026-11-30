# 星云智仓 CloudERP 智能客服系统

基于 **FastAPI + LangChain + Milvus + PostgreSQL + Google Gemini Embedding + 智谱 GLM** 构建的企业级智能客服与知识库问答工作台。

系统面向电商卖家与全渠道零售商的云端订单管理（OMS）与仓储物流协同（WMS）业务场景，支持 **SSE 实时流式输出、按指代触发的多轮问题改写、双层向量缓存（内存 LRU + SQLite）、四级语义结构化知识库切分** 以及 **PostgreSQL 多会话持久化记忆**。

---

## 一、 核心架构与特性

### 1. 全链路处理流程

```text
用户输入 (web/index.html)
  │
  ▼  POST /api/chat/stream (SSE 流式)
FastAPI 异步路由 (app/main.py)
  │
  ▼
中间件管道 (app/agent/middleware.py)
  ├─ RateLimitMiddleware      ──► 会话级滑动窗口限流（默认 30 次/分钟）
  ├─ InputSanitizeMiddleware  ──► 空白字符清洗与长度截断（上限 500 字）
  ├─ GuardrailMiddleware      ──► 越狱 / 提示词注入 / 高危指令拦截
  ├─ TimingAndAuditMiddleware ──► 全链路毫秒级分段耗时打点与审计日志
  └─ OutputPolishMiddleware   ──► 输出兜底与格式清理
  │
  ▼
智能路由与编排 (app/agent/service.py)
  ├─ 路由 1 [history]    ──► 历史提问查询（直接读取 PostgreSQL 用户历史问题）
  ├─ 路由 2 [info_agent] ──► 产品身份与能力快问子 Agent（秒级响应，附带核心知识溯源）
  └─ 路由 3 [rag]        ──► 标准 RAG 问答链路：
       ├─ 1. 按需问题改写 ──► 仅当存在历史且命中指代词/短追问时异步调用 LLM 补全主语
       ├─ 2. 双层向量缓存 ──► L1 内存 LRU (2048条) -> L2 SQLite (WAL) -> Google Gemini API
       ├─ 3. Milvus 检索  ──► 隔离库 db_ragai / 集合 coll_ai (3072维 COSINE Top-3 阈值过滤)
       └─ 4. 流式生成回答 ──► LLM.astream() 逐帧推送 meta / delta / done 事件并落库 PG
```

### 2. 三层混合存储设计

| 存储组件 | 库 / 表 / 文件名 | 核心职责 | 关键设计 |
| :--- | :--- | :--- | :--- |
| **PostgreSQL** | `chat_history` 库<br>`chat_sessions` / `chat_messages` | 多用户会话管理、对话历史持久化与审计元数据 | `ThreadedConnectionPool` 连接池；`JSONB` 存储耗时指标与溯源片段；倒序分页取最新历史 |
| **Milvus** | `db_ragai` 库<br>`coll_ai` 集合 | 知识库语义向量检索 | 独立数据库隔离；`3072` 维 `FLOAT_VECTOR` + `AUTOINDEX (COSINE)`；存储 `section`、`title`、`type` 等元数据 |
| **SQLite + 内存** | `data/embedding_cache.db` | Embedding 向量双层缓存 | `OrderedDict` L1 内存缓存 + SQLite `WAL` 模式 L2 磁盘持久化；`float32` 二进制存储（单条约 12 KB） |

---

## 二、 目录结构说明

```text
customer_agent/
├── app/
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── info_agent.py        # 身份与系统能力检索子 Agent
│   │   ├── middleware.py        # 中间件管道（限流、清洗、安全护栏、审计、输出润色）
│   │   ├── prompts.py           # 客服系统人设提示词与多轮指代改写提示词模板
│   │   └── service.py           # 核心异步编排服务（路由分发、按需改写、SSE 流式生成、分段计时）
│   ├── db/
│   │   └── postgres.py          # PostgreSQL 连接池与会话/消息 CRUD 操作
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── retriever.py         # 双层向量缓存（EmbeddingCache）与 Milvus 检索器（RagRetriever）
│   │   └── splitter.py          # 知识库四级语义结构切分器与章节面包屑注入（CCH）
│   ├── __init__.py
│   ├── config.py                # 环境变量加载与启动安全校验
│   ├── main.py                  # FastAPI 应用入口、CORS、Token 鉴权与 REST/SSE 接口定义
│   └── schemas.py               # Pydantic 请求/响应数据模型与字段长度校验
├── data/
│   ├── knowledge.txt            # 星云智仓 CloudERP 业务知识库（版本套餐、超额计费、退款发票、FAQ）
│   └── embedding_cache.db       # 运行后自动生成的本地 SQLite 向量缓存文件
├── scripts/
│   ├── check_connections.py     # PostgreSQL 与 Milvus 连通性及集合状态自检脚本
│   ├── ingest_knowledge.py      # 知识库结构化切分、向量化与 Milvus 重建入库脚本
│   └── benchmark_latency.py     # 三种典型对话场景端到端分段耗时压测脚本
├── web/
│   └── index.html               # 双栏 SaaS 智能客服工作台（SSE 打字机渲染、溯源折叠、多会话持久化）
├── .env.example                 # 环境变量配置模板
├── .gitignore                   # Git 忽略规则
├── requirements.txt             # Python 依赖清单
└── README.md                    # 项目说明文档
```

---

## 三、 环境准备与快速启动

### 1. 基础环境要求
* **Python**：`3.11` 或 `3.12`（推荐 Conda 独立环境）
* **PostgreSQL**：`14+`（需提前创建好数据库 `chat_history` 及对应用户权限）
* **Milvus**：`2.4+`（Standalone 或 Docker 部署，默认端口 `19530`）
* **外部 API Key**：
  * Google Gemini API Key（用于 `gemini-embedding-001` 生成 3072 维向量）
  * 智谱 AI API Key（用于 `glm-5.3-flash` 等 OpenAI 兼容对话模型）

### 2. 安装 Python 依赖

在项目根目录（`customer_agent/`）下执行：

```bash
pip install -r requirements.txt
```

### 3. 配置环境变量

复制 `.env.example` 为 `.env`，并填入真实的数据库密码与 API 密钥：

```bash
cp .env.example .env
```

Windows PowerShell 可执行：

```powershell
Copy-Item .env.example .env
```

编辑 `.env` 文件，重点确认以下配置项：

```env
# === Milvus 向量数据库 ===
MILVUS_URI=http://localhost:19530
MILVUS_DB_NAME=db_ragai
MILVUS_COLLECTION_NAME=coll_ai
EMBED_DIM=3072

# === Embedding 模型 (Google Gemini) ===
EMBED_MODEL_NAME=gemini-embedding-001
GOOGLE_API_KEY=your_google_api_key_here

# === 知识库与检索阈值 ===
KNOWLEDGE_FILE=data/knowledge.txt
RAG_SCORE_THRESHOLD=0.55

# === PostgreSQL 对话历史库 ===
PG_HOST=127.0.0.1
PG_PORT=5432
PG_USER=chatuser
PG_PASSWORD=your_strong_pg_password
PG_DB=chat_history

# === LLM 对话模型 (智谱 OpenAI 兼容接口) ===
ZHIPUAI_API_KEY=your_zhipuai_api_key_here
ZHIPUAI_BASE_URL=https://open.bigmodel.cn/api/paas/v4/
LLM_MODEL=glm-5.3-flash

# === 多轮改写与安全配置 ===
ENABLE_QUESTION_REWRITE=true
API_ACCESS_TOKEN=
RATE_LIMIT_PER_MINUTE=30
CORS_ORIGINS=http://127.0.0.1:8000,http://localhost:8000
```

> **安全提示**：`app/config.py` 在服务启动时会自动执行 `settings.validate()`，若 `PG_PASSWORD`、`ZHIPUAI_API_KEY` 或 `GOOGLE_API_KEY` 为空，服务将拒绝启动并给出明确的缺失项提示。

### 4. 数据库连通性自检与知识库入库

确保 PostgreSQL 与 Milvus 服务均已启动后，在项目根目录使用模块化命令运行脚本：

```bash
# 1. 检查 PostgreSQL 建表读写与 Milvus 连通性
python -m scripts.check_connections

# 2. 对 data/knowledge.txt 执行结构化切分并写入 Milvus (db_ragai.coll_ai)
python -m scripts.ingest_knowledge
```

入库成功输出示例：
```text
结构化切分完成，共 30 个分块，正在获取向量...
向量生成完成 | 维度: 3072 | 缓存统计: {'memory_items': 30, 'disk_items': 30, 'hits': 0, 'misses': 30}
入库完成 | 数据库: db_ragai | 集合: coll_ai | 统计: {'row_count': 30}
```

### 5. 启动 Web 服务

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

服务启动后：
* **客服工作台前端**：浏览器访问 `http://127.0.0.1:8000/`
* **交互式 API 文档 (Swagger)**：浏览器访问 `http://127.0.0.1:8000/docs`

---

## 四、 API 接口说明

若 `.env` 中配置了 `API_ACCESS_TOKEN`（非空），调用业务接口时需在请求头中附带 `X-API-Key: <your_token>`。

| 方法 | 路径 | 说明 | 请求体 / 参数示例 |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | 返回前端工作台页面 `web/index.html` | 无 |
| `GET` | `/health` | 服务健康检查 | 返回 `{"status": "ok"}` |
| `GET` | `/api/sessions` | 获取 PostgreSQL 中持久化的历史会话列表 | Query: `limit=50` |
| `POST` | `/api/sessions` | 创建或激活指定 `thread_id` 会话 | `{"thread_id": "merchant_101"}` |
| `POST` | `/api/chat/stream` | **SSE 流式对话接口**（推荐） | `{"question": "基础版多少钱？", "thread_id": "web_user_01"}` |
| `POST` | `/api/chat` | 非流式同步格式兼容对话接口 | `{"question": "基础版多少钱？", "thread_id": "web_user_01"}` |
| `GET` | `/api/history/{thread_id}` | 查询指定会话的历史消息记录 | Path: `thread_id`, Query: `limit=50` |
| `POST` | `/api/clear` | 清空指定会话的聊天记录 | `{"thread_id": "web_user_01"}` |

### SSE 流式响应事件格式 (`/api/chat/stream`)

接口返回 `text/event-stream`，按顺序推送以下事件帧：

1. **`event: meta`**：检索与意图改写完成后立即推送，包含路由类型、改写后的独立问题及命中的知识库片段：
   ```json
   {"thread_id": "web_user_01", "route": "rag", "rewritten_question": null, "sources": [...]}
   ```
2. **`event: delta`**：大模型流式生成的增量文本块：
   ```json
   {"content": "基础版不支持按月单买..."}
   ```
3. **`event: done`**：整轮对话结束并落库 PostgreSQL 后推送，包含各阶段毫秒级耗时指标：
   ```json
   {"timings": {"pg_read_ms": 12.1, "rewrite_ms": 0.0, "retrieve_ms": 1.8, "llm_ms": 1850.4, "pg_write_ms": 14.2, "ttft_ms": 420.5, "total_ms": 1879.0}}
   ```
4. **`event: error`**：发生异常时推送错误详情 `{"detail": "..."}`。

---

## 五、 知识库更新与运维工具

### 1. 修改知识库内容后重新入库
直接编辑 `data/knowledge.txt`（保持 `===` 一级章节分隔线、`1.` 二级数字条目及 `问：/答：` 格式），随后重新执行：

```bash
python -m scripts.ingest_knowledge
```

*未修改的分块会自动命中 `data/embedding_cache.db` 本地向量缓存，仅新增或修改的文本块会调用 Gemini API 重新计算向量。*

### 2. 运行端到端性能测速脚本
用于测试首次冷查询、二次缓存命中以及多轮指代触发改写时的各阶段耗时对比：

```bash
python -m scripts.benchmark_latency
```

### 3. 查看向量缓存命中统计

```bash
python -c "from app.rag.retriever import rag_retriever; print(rag_retriever.cache.stats())"
```

---

## 六、 常见问题排查

1. **导入报错 `ModuleNotFoundError: No module named 'app'`**
   * 请在 `customer_agent/` 根目录下使用 `python -m scripts.xxx` 方式运行脚本，避免直接执行 `python scripts/xxx.py` 导致工作目录未加入 `sys.path`。
2. **启动报错 `psycopg2.OperationalError: Connection refused`**
   * 请检查 PostgreSQL 服务是否已启动，并核对 `.env` 中的 `PG_HOST`、`PG_PORT`、`PG_USER`、`PG_PASSWORD` 与 `PG_DB` 是否正确。
3. **智谱接口报错 `Error code: 1210`（不支持关闭思考）**
   * `glm-5.3-flash` 等强制思考模型不支持传入 `thinking={"type": "disabled"}`，代码已在 `app/agent/service.py` 中配置 `reasoning_effort="low"` 降低首字延迟；如需完全跳过思考阶段，可在 `.env` 中将 `LLM_MODEL` 修改为 `glm-4-flash`。
