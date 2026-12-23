# Backend Learning — RAG & Agent API

一个基于 **FastAPI** 构建的后端学习与实践项目，将 REST API、数据库、缓存、鉴权、RAG 检索增强生成和 Agent 工具调用整合到同一服务中。项目重点是后端工程能力，而不是训练大模型。

## 功能概览

| 模块 | 实现内容 |
|---|---|
| API 服务 | FastAPI 路由、Pydantic 请求校验、统一异常处理 |
| 用户与鉴权 | 用户注册/登录、Argon2 密码哈希、JWT access token |
| 数据持久化 | SQLAlchemy 2.x、MySQL、用户与文档数据模型 |
| 缓存 | Redis 缓存文档和检索结果，索引版本参与检索缓存键 |
| RAG | Embedding 向量检索、BM25 检索、Reranker 重排、答案生成与引用校验 |
| Agent | LLM Tool Calling、工具参数校验、失败重试、对话历史与 Token 统计 |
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
    API --> Agent[Agent API]

    Auth --> MySQL[(MySQL)]
    Docs --> MySQL
    Docs --> Redis[(Redis)]
    RAG --> Redis
    RAG --> Retrieval[Hybrid Retrieval]
    Retrieval --> Embedding[Embedding Search]
    Retrieval --> BM25[BM25 Search]
    Retrieval --> Reranker[Reranker]
    Reranker --> LLM[DeepSeek API]
    Agent --> Tools[Tool Registry]
    Tools --> Retrieval
    Agent --> Redis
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

### Agent 能力

Agent 通过模型的 Tool Calling 能力选择并调用工具，目前注册了：

- `calculator`：计算两个数字之和。
- `search_documents`：检索 RAG 文档。

工具调用包含参数解析、Pydantic 校验、异常处理、有限次数重试和执行 Trace。对话历史保存在 Redis 中，默认保留最近 5 轮，并设置 1 小时过期时间。接口同时返回步骤数、Token 用量、工具调用次数和执行轨迹。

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
| POST | `/agent/chat` | Agent 对话与工具调用 | 否 |
| POST | `/documents/upload` | 上传 TXT 并异步重建索引 | 否 |
| GET | `/index-tasks/{task_id}` | 查询索引重建任务状态 | 否 |

文档 CRUD 接口使用 JWT。登录成功后，在请求头中携带：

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

```json
{
  "question": "Calculate 17.5 + 22.8",
  "session_id": "demo-session",
  "max_steps": 5,
  "max_total_tokens": 1000
}
```

## 项目结构

```text
backend_learning/
├── main.py                 # FastAPI 应用、生命周期、中间件和异常处理
├── routers/
│   ├── auth.py             # 注册、登录、当前用户
│   ├── documents.py        # 文档 CRUD
│   └── rag.py              # 检索与问答
├── services/
│   └── document_service.py # 文档业务逻辑与缓存
├── schemas.py              # Pydantic 数据模型
├── models.py               # SQLAlchemy ORM 模型
├── database.py             # MySQL 连接与 Session
├── auth.py                 # 密码哈希与 JWT
├── redis_demo.py           # Redis 客户端与缓存示例
├── rag_service.py          # RAG 服务封装
├── index_tasks.py          # 文档索引重建任务
├── agent_demo.py           # Agent 循环、工具注册与执行
├── agent_session.py        # Agent 会话持久化和历史裁剪
├── rate_limit.py           # Redis 请求限流
├── request_context.py      # 请求上下文与 Request ID
├── logging_config.py       # JSON 日志与轮转
├── compose.yaml            # Docker Compose 配置
├── Dockerfile              # 后端镜像构建
├── nginx/
│   └── nginx.conf          # Nginx 反向代理配置
├── test_*.py               # 自动化测试
├── indexes/                # 本地索引数据，运行时生成/提供
├── uploads/                # 上传文件，运行时生成
└── logs/                   # 应用日志，运行时生成
```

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

在项目工作区根目录执行以下命令，创建 ORM 对应的数据表：

```powershell
docker compose -f backend_learning/compose.yaml exec backend python -c "import models; from database import Base, engine; Base.metadata.create_all(bind=engine)"
```

如果选择在本机 Python 环境初始化数据库，请在配置好环境变量并安装依赖后执行同一段 Python 命令。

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

## 测试

项目包含针对 API、文档 CRUD、Redis 缓存、Agent 工具执行与会话、请求 ID 和并发控制的 Pytest 测试。

测试前需要配置 Redis、MySQL 测试数据库 `rag_learning_test` 和所需环境变量。测试夹具会重建测试数据库中的表，**不要将生产数据库配置为测试数据库**。

运行：

```powershell
pytest -q
```

## 设计要点

- **缓存一致性**：文档更新或删除后清除对应 Redis 缓存；检索缓存键包含索引版本，索引更新后旧缓存自然失效。
- **并发控制**：问答接口使用 Semaphore 限制同时执行的 RAG/LLM 任务，并将同步耗时操作卸载到线程。
- **请求追踪**：每个 HTTP 请求生成独立 Request ID，并写入响应头和 JSON 日志。
- **异常处理**：将 LLM 超时、连接失败、上游限流和状态错误映射为明确的 HTTP 状态码。
- **索引更新**：上传 TXT 后通过后台任务构建新索引，加载成功后更新活动索引目录和索引版本。

## 当前边界

- Dockerfile 安装的是 **CPU 版 PyTorch**，当前容器配置不使用 CUDA。
- 本仓库的 Docker 构建依赖工作区中的同级 `llm/RAG/` 目录，因此不能直接把仓库单独放在任意目录后执行 Compose 构建。
- 用户注册、文档 CRUD 使用 JWT；当前 RAG、Agent 和上传接口尚未统一接入用户鉴权。
- `/delay`、`/documents/process` 等接口主要用于学习和验证异步、阻塞及后台任务行为，不属于核心业务流程。

---

本项目用于记录和实践 Python 后端工程能力，重点覆盖 API 设计、数据持久化、缓存、鉴权、并发控制、RAG 服务集成和 Agent 工作流。
