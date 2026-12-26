# Backend Learning — RAG & Agent API

一个基于 **FastAPI** 构建的 RAG 与 Agent 后端实践项目，将 REST API、数据库、缓存、鉴权、混合检索、LLM 工具调用和任务规划整合到同一代码库中。核心 Agent 循环采用 Python 实现，重点是 AI 应用的后端工程能力，而不是训练大模型。

## 功能概览

| 模块 | 实现内容 |
|---|---|
| API 服务 | FastAPI 路由、Pydantic 请求校验、统一异常处理 |
| 用户与鉴权 | 用户注册/登录、Argon2 密码哈希、JWT access token |
| 数据持久化 | SQLAlchemy、MySQL、用户、文档与长期记忆模型 |
| 缓存 | Redis 缓存文档和检索结果，索引版本参与检索缓存键 |
| RAG | Embedding 向量检索、BM25 检索、Reranker 重排、答案生成与引用校验 |
| Agent | 自主工具选择、并行 Tool Calling、参数校验、失败重试、上下文预算与执行 Trace |
| Memory | Redis 短期会话、MySQL 用户偏好、用户隔离与写入授权 |
| Planning | 独立的 Plan-and-Execute 原型、DAG 依赖校验、执行状态和重新规划 |
| Agentic RAG | 多轮检索、查询改写提示、证据去重与充分性判断、证据不足拒答 |
| Evaluation | Pytest 回归测试、真实 LLM 小型评测集、成功率与调用成本统计 |
| 异步与并发 | BackgroundTasks、asyncio、线程池卸载、Semaphore 并发限制 |
| 稳定性与可观测性 | 请求 ID、JSON 结构化日志、日志轮转、LLM 异常映射、限流 |
| 部署 | Docker、Docker Compose、Nginx 反向代理 |

## 系统架构

```mermaid
flowchart TD
    Client[Client] --> Nginx[Nginx :8080]
    Nginx --> API[FastAPI :8000]
    API --> Auth[Auth Router]
    API --> Docs[Documents Router]
    API --> RAG[RAG Router]
    API --> Agent[Agent Chat / Runner]
    Auth --> MySQL[(MySQL)]
    Docs --> MySQL
    Docs --> Redis[(Redis)]
    RAG --> Redis
    RAG --> Retrieval[Hybrid Retrieval]
    RAG --> LLM[DeepSeek / OpenAI-compatible API]
    Retrieval --> Embedding[Embedding Search]
    Retrieval --> BM25[BM25 Search]
    Retrieval --> Reranker[Reranker]
    Agent --> LLM
    Agent --> Tools[Tool Registry]
    Agent --> Redis
    Agent --> MySQL
    Tools --> Retrieval
    Tools --> MySQL
    Agent --> Evidence[Evidence Evaluation]
    Evidence --> LLM
```

### RAG 检索流程

1. 将用户问题转换为向量。
2. 分别执行向量检索和 BM25 检索。
3. 根据检索结果进行融合与重排。
4. 构建 Prompt 并调用 LLM 生成答案。
5. 校验答案中的引用编号，并返回对应来源片段。

当前使用的模型：

- Embedding：`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- Reranker：`cross-encoder/ms-marco-MiniLM-L-6-v2`
- LLM：通过 OpenAI 兼容接口调用 DeepSeek，模型名称由环境变量配置。

### Agent 核心实现

Agent 通过 OpenAI 兼容接口进行 Tool Calling。与 `/ask` 的固定 RAG 流程不同，`/agent/chat` 由 LLM 决定是否调用工具以及选择哪些工具。

```mermaid
flowchart TD
    User[用户请求] --> Context[会话历史、长期记忆与上下文预算]
    Context --> LLM[LLM 决策]
    LLM --> Call{是否调用工具}
    Call -->|是| Tools[校验参数并执行工具]
    Tools --> Observe[保存工具结果与 Trace]
    Observe --> Context
    Call -->|否| Mode{RAG 模式}
    Mode -->|否| Answer[最终答案]
    Mode -->|是| Evidence{证据充分}
    Evidence -->|是| Answer
    Evidence -->|否且有剩余步数| Context
    Evidence -->|否且达到步数上限| Refuse[证据不足]
```

#### 工具注册与执行

| 工具 | 功能 |
|---|---|
| `calculator` | 计算两个数字之和 |
| `search_documents` | 检索知识库中的相关文档片段 |
| `save_memory` | 保存或更新当前用户的长期偏好（需要写入授权） |

- 使用 Pydantic 校验工具参数；未知工具、无效 JSON 和参数校验失败返回可供模型处理的错误信息。
- 同一轮多个工具调用由 `ThreadPoolExecutor` 执行（默认最多 3 个工作线程），执行结果按原调用顺序回填。
- 对超时及连接异常进行有限次数重试，使用指数退避和随机抖动。
- 返回工具名称、调用 ID、执行状态、尝试次数和耗时，并统计 LLM 调用产生的 Token 用量。

#### Context Engineering 与 Memory

- Redis 会话按用户 ID 与 session ID 隔离，保留最近 5 轮用户对话，并设置 1 小时过期时间。
- MySQL 的 `user_memories` 表保存 `language`、`learning_goal`、`learning_style` 等偏好，按用户和记忆键唯一约束；后续请求将偏好注入模型上下文。
- 仅当已登录用户的问题以“请记住”开头时，开放 `save_memory` 工具，并在工具执行时再次检查写入权限。
- 使用序列化消息的字符数近似控制上下文预算，并限制检索结果长度、Agent 循环步数、工具调用数与可选的累计 Token 预算。字符数并非真实模型 Token 数；累计 Token 预算在调用后检查，并非严格的预先成本上限。

#### Agentic RAG

当 `rag_mode=true` 时，Agent 根据问题生成独立查询，按需要多轮检索，按 `chunk_id` 汇总证据。模型尝试结束时，会调用证据充分性评估；若证据不足且仍有剩余步数，将缺失信息反馈给 Agent 继续检索，达到步数上限时可返回 `insufficient_evidence`。

#### Planning（独立原型）

`app/agent/planner.py` 实现 Plan-and-Execute 的独立调用入口 `run_planned_agent()`：

1. Planner 通过 LLM 生成最多 6 个子任务及其依赖。
2. Python 校验任务 ID、未知依赖和环路，并通过拓扑排序确定执行顺序。
3. Executor 复用 `run_agent()` 逐个执行可用子任务，记录任务状态和结果，依赖失败的任务标记为 `blocked`。
4. 如有未完成任务，允许重新规划一次，并将已完成的结果提供给后续计划。

该模块目前是独立的学习原型，尚未接入 `/agent/chat`，也没有实现 DAG 子任务级并行调度。

## API 接口

启动服务后可以通过 Swagger UI 查看完整请求与响应结构：

- `/docs`：Swagger UI
- `/redoc`：ReDoc

### 核心接口

| 方法 | 路径 | 说明 | 鉴权 |
|---|---|---|---|
| GET | `/health` | 健康检查 | 否 |
| POST | `/auth/register` | 注册用户 | 否 |
| POST | `/auth/login` | 用户登录，获取 JWT | 否 |
| GET | `/auth/me` | 获取当前用户信息 | Bearer Token |
| POST | `/documents` | 创建文档记录 | Bearer Token |
| GET | `/documents/{doc_id}` | 获取文档 | Bearer Token |
| PATCH | `/documents/{doc_id}` | 修改文档标题 | Bearer Token |
| DELETE | `/documents/{doc_id}` | 删除文档 | Bearer Token |
| GET | `/search` | 检索相关文档片段 | 否 |
| POST | `/ask` | RAG 问答并返回引用来源 | 否 |
| POST | `/agent/chat` | Agent 对话、工具调用与记忆 | Bearer Token |
| POST | `/documents/upload` | 上传 TXT 并异步重建索引 | 否 |
| GET | `/index-tasks/{task_id}` | 查询索引重建任务状态 | 否 |

文档 CRUD、`/auth/me` 和 `/agent/chat` 使用 JWT。登录成功后，在请求头中携带：

```http
Authorization: Bearer <access_token>
```

### RAG 问答示例

```http
POST /ask
Content-Type: application/json
```

```json
{
  "question": "What is a Transformer?",
  "top_k": 5,
  "rerank": false,
  "temperature": 0.7
}
```

`/ask` 使用 Redis 实现按客户端 IP 的请求限流，默认每分钟最多 60 次；同时通过 Semaphore 将 RAG/LLM 问答并发数限制为 3。检索和模型调用通过线程卸载，避免阻塞 FastAPI 事件循环。

### Agent 对话示例

```http
POST /agent/chat
Authorization: Bearer <access_token>
Content-Type: application/json
```

```json
{
  "question": "使用计算器计算 17.5 + 22.8",
  "session_id": "demo-session",
  "max_steps": 5,
  "max_total_tokens": 5000,
  "rag_mode": false
}
```

返回 `answer`、`status`、`steps`、`prompt_tokens`、`completion_tokens`、`total_tokens`、`tool_calls_count`、`elapsed` 和 `traces`。执行状态包括 `completed`、`max_steps_exceeded`、`token_budget_exceeded`、`context_exceeded`、`insufficient_evidence`、`tool_budget_exceeded`。

知识库问答时将 `rag_mode` 设置为 `true`；如需保存支持的长期偏好，可发送“请记住，我偏好使用 Python”，并复用同一用户身份进行后续对话。

## 项目结构

```text
backend_learning/
├── app/
│   ├── main.py                    # FastAPI 应用、生命周期、中间件与异常处理
│   ├── schemas.py                 # Pydantic 请求与响应模型
│   ├── agent/
│   │   ├── runner.py              # Agent Loop、工具注册、并行执行与预算
│   │   ├── planner.py             # Plan-and-Execute 原型
│   │   ├── rag.py                 # 证据充分性评估
│   │   └── session.py             # Redis 会话与历史裁剪
│   ├── core/
│   │   ├── security.py            # 密码哈希与 JWT
│   │   ├── redis_client.py        # Redis 客户端
│   │   ├── rate_limit.py          # 请求限流
│   │   ├── logging_config.py      # JSON 日志与轮转
│   │   ├── request_context.py     # Request ID
│   │   └── paths.py               # 项目根路径
│   ├── db/
│   │   ├── database.py            # SQLAlchemy 连接与 Session
│   │   └── models.py              # 用户、文档、长期记忆 ORM 模型
│   ├── routers/
│   │   ├── auth.py
│   │   ├── documents.py
│   │   └── rag.py
│   └── services/
│       ├── document_service.py
│       ├── memory_service.py
│       ├── rag_service.py
│       └── index_tasks.py
├── tests/                         # Pytest 与共享 fixtures
├── evaluations/
│   └── agent_eval.py              # 真实 LLM 效果与成本评测
├── scripts/                       # 手动检查、学习示例与压测
├── nginx/
│   └── nginx.conf
├── Dockerfile
├── Dockerfile.dockerignore
├── compose.yaml
├── requirements.txt
├── README.md
├── indexes/                       # 本地准备或生成，不提交 Git
├── uploads/                       # 运行时生成，不提交 Git
└── logs/                          # 运行时生成，不提交 Git
```

业务模块独立于测试、评测和实验脚本；通过 `app.core.paths.PROJECT_ROOT` 统一定位 `.env` 和日志目录。命令行入口请从仓库根目录使用 `python -m` 或 `uvicorn app.main:app`，而非直接执行包内文件。

## 本地部署

### 运行环境

- Python 3.11
- MySQL
- Redis
- DeepSeek API Key（通过 OpenAI 兼容 SDK 调用）
- 可访问 Hugging Face 模型仓库的网络环境，或已准备好的模型缓存和索引文件

### 1. 准备环境变量

在 `backend_learning/.env` 中配置以下变量。不要将真实密钥提交到 Git：

```dotenv
# MySQL
MYSQL_USER=root
MYSQL_PASSWORD=your_mysql_password
MYSQL_HOST=127.0.0.1
MYSQL_PORT=3307

# Redis
REDIS_HOST=127.0.0.1
REDIS_PORT=6379

# JWT
JWT_SECRET_KEY=replace_with_a_long_random_secret

# DeepSeek
DEEPSEEK_API_KEY=your_deepseek_api_key
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-flash
```

Docker Compose 会将 MySQL 和 Redis 地址覆盖为 Docker 网络中的 `rag-mysql:3306` 和 `rag-redis:6379`。本地直接运行 Python 时则使用上面配置的地址。

### 2. 准备数据库

先创建应用数据库：

```sql
CREATE DATABASE rag_learning CHARACTER SET utf8mb4;
```

在 Docker backend 容器已启动后，从项目工作区根目录执行以下命令，创建 ORM 对应的数据表：

```powershell
docker compose -f backend_learning/compose.yaml exec backend python -c "from app.db import models; from app.db.database import Base, engine; Base.metadata.create_all(bind=engine)"
```

如果选择在本机 Python 环境初始化数据库，请在配置好环境变量并安装依赖后，从 `backend_learning/` 执行：

```powershell
python -c "from app.db import models; from app.db.database import Base, engine; Base.metadata.create_all(bind=engine)"
```

### 3. 准备 RAG 运行数据

索引数据不会随 Git 仓库提交。服务启动时会优先读取 Redis 中的 `rag:active_index_dir`；该值不存在时，默认读取：

```text
indexes/20e988a3a5664a3ca8bd4d05e40e357c
```

请确保对应索引目录及其 Embedding、Chunk 和 BM25 数据已准备好。首次启动还可能需要下载 Embedding 和 Reranker 模型。

### 4. 启动服务

本项目的 Docker 构建上下文是**项目工作区根目录**，因为 Dockerfile 除了需要 `backend_learning/`，还会复制同级的 `llm/RAG/` 源码。推荐目录关系如下：

```text
project-root/
├── backend_learning/   # 本仓库
└── llm/
    └── RAG/            # RAG 检索流水线源码
```

同时需要预先准备 Docker 外部网络 `rag-backend`，并将已有的 MySQL、Redis 容器（容器名分别为 `rag-mysql`、`rag-redis`）接入该网络。若尚未创建网络，可执行：

```powershell
docker network create rag-backend
docker network connect rag-backend rag-mysql
docker network connect rag-backend rag-redis
```

从 `project-root/` 执行：

```powershell
docker compose -f backend_learning/compose.yaml up -d --build
```

服务地址：

| 服务 | 地址 |
|---|---|
| FastAPI（直连） | http://127.0.0.1:8001 |
| Swagger UI（直连） | http://127.0.0.1:8001/docs |
| Nginx 入口 | http://127.0.0.1:8080 |
| Swagger UI（经 Nginx） | http://127.0.0.1:8080/docs |

查看运行状态和日志：

```powershell
docker compose -f backend_learning/compose.yaml ps
docker compose -f backend_learning/compose.yaml logs -f backend
docker compose -f backend_learning/compose.yaml logs -f nginx
```

Compose 将索引目录和上传目录挂载到宿主机，并使用独立的 Hugging Face 缓存卷，容器重建后可以保留这些运行数据。

### 5. 直接运行 Python（开发环境）

如不使用 Docker backend，可在本地启动。确保 MySQL、Redis、索引数据以及 `llm/RAG` 源码和对应依赖已经准备好。从 `backend_learning/` 执行（PowerShell 示例）：

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = (Resolve-Path ../llm).Path
python -m uvicorn app.main:app --reload --port 8001
```

这里的 `PYTHONPATH` 用于导入同级 `llm` 项目中的 `RAG` 包；如果已经通过其他方式安装或配置该包，可跳过此设置。

## 测试与评测

### Pytest 回归测试

项目包含针对 API、文档 CRUD、Redis 缓存、Agent 工具执行与会话、请求 ID 和并发控制的测试。既有测试记录为 65 个用例通过；完成目录重构后，本地完整 pytest 回归再次通过。

测试前需要配置 Redis、MySQL 测试数据库 `rag_learning_test` 和所需环境变量，并安装测试依赖。测试夹具会重建测试数据库中的表，**不要将生产数据库配置为测试数据库**。

从仓库根目录执行：

```powershell
python -m pip install pytest httpx
python -m pytest -q
```

### Agent Evaluation

与 Mock 测试不同，`evaluations/agent_eval.py` 直接调用真实 LLM 和 RAG 检索服务。评测集包含 6 条用例：单次计算、复合计算、无需工具的对话、单事实检索、多事实检索及知识库证据不足的拒答。

在准备好 `.env`、RAG 依赖、模型缓存及脚本中指定的莎士比亚语料索引后，从仓库根目录执行：

```powershell
python -m evaluations.agent_eval
```

评测检查：

- **答案**：是否包含所有预期关键词。
- **工具选择**：是否使用所需工具且达到最低调用次数，没有额外工具类型。
- **状态**：是否返回预期执行状态（预期拒答也可以视为成功）。
- **成本**：累计 Token、工具调用次数和端到端耗时。

任务成功率要求上述答案、工具与状态检查同时通过。

**本地评测记录（2026-12-26，单次运行）**

| 指标 | 结果 |
|---|---:|
| 用例数 | 6 |
| 任务成功率 | 6/6（100%） |
| 工具选择通过率 | 6/6（100%） |
| 总 Token 用量 | 87,070 |
| 平均 Token 用量 | 14,511.67 |
| 平均工具调用次数 | 3.0 |
| 平均响应耗时 | 4.75 s |

本轮评测显式使用 100,000 字符的上下文预算，单次检索输出默认约 10,000 字符；普通 Agent API 的默认上下文预算为 16,000 字符，因此两者的运行条件不同。由于评测集较小、LLM 输出存在随机性，且答案使用关键词匹配，上述指标不代表通用任务准确率、语义正确率或引用忠实度。

评测还发现，证据不足的拒答用例调用检索工具 8 次、消耗 50,121 个 Token，显示后续优化应关注无效重复检索与尽早停止，而不仅是扩大上下文预算。

## 设计要点

- **缓存一致性**：文档更新或删除后清除对应 Redis 缓存；检索缓存键包含索引版本，索引更新后旧缓存自然失效。
- **并发控制**：问答接口使用 Semaphore 限制同时执行的 RAG/LLM 任务，并将同步耗时操作卸载到线程；Agent 使用线程池并行执行同一轮工具调用。
- **上下文与执行预算**：按用户轮次裁剪历史，近似限制上下文字符数和检索结果大小，并设置循环、工具调用与累计 Token 预算。
- **记忆隔离**：会话和长期记忆绑定登录用户，记忆写工具需要显式授权。
- **请求追踪**：每个 HTTP 请求生成独立 Request ID，并写入响应头和 JSON 日志。
- **异常处理**：将 LLM 超时、连接失败、上游限流和状态错误映射为明确的 HTTP 状态码。
- **索引更新**：上传 TXT 后通过后台任务构建新索引，加载成功后更新活动索引目录和索引版本。

## 当前边界

- Dockerfile 安装的是 **CPU 版 PyTorch**，当前容器配置不使用 CUDA。
- 本仓库的 Docker 构建依赖工作区中的同级 `llm/RAG/` 目录，因此不能直接把仓库单独放在任意目录后执行 Compose 构建。
- `/auth/me`、文档 CRUD 和 `/agent/chat` 已接入 JWT 鉴权；当前 `/search`、`/ask`、上传及索引任务接口尚未统一接入用户鉴权或租户级知识库权限。
- Planning 是独立原型，尚未接入正式 API；上下文成本使用字符数近似，Agentic RAG 引用忠实度尚未进行程序化校验。
- 本项目是学习与展示性质的后端实践，不是已经具备生产级 SLA、全面权限控制与评测覆盖的服务。
- `/delay`、`/documents/process` 等接口主要用于学习和验证异步、阻塞及后台任务行为，不属于核心业务流程。

---

本项目用于展示 Python AI 应用后端的工程实践：API 设计、数据持久化、缓存、鉴权、并发控制、RAG 服务集成，以及从手写 Agent Loop 到规划、记忆、可靠性与评测的实现。
