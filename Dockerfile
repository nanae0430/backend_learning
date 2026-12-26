
FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY backend_learning/requirements.txt ./

# 安装 CPU 版 PyTorch
RUN python -m pip install --no-cache-dir torch \
    --index-url https://download.pytorch.org/whl/cpu

# 安装后端依赖
RUN python -m pip install --no-cache-dir -r requirements.txt

# 复制 FastAPI 后端
COPY backend_learning/ ./

# 只复制 RAG 运行需要的源码
COPY llm/RAG/__init__.py ./RAG/__init__.py
COPY llm/RAG/rag.py ./RAG/rag.py
COPY llm/RAG/pipeline/ ./RAG/pipeline/

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]