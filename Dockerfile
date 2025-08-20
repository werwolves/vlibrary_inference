# 构建阶段
FROM ghcr.io/astral-sh/uv:python3.12-bookworm as builder
# FROM python:3.12-slim as builder

# # 安装uv
# RUN "curl -LsSf https://astral.sh/uv/install.sh | sh"

# 设置工作目录
WORKDIR /build

# 复制依赖文件
COPY pyproject.toml uv.lock ./

# 创建虚拟环境并安装依赖

RUN uv sync --frozen

# 运行阶段
FROM ghcr.io/astral-sh/uv:python3.12-bookworm
# FROM python:3.12-slim
RUN apt-get update && apt-get install -y libzbar0 && rm -rf /var/lib/apt/lists/*
# 设置工作目录
WORKDIR /vlibrary_inference

# 复制虚拟环境
COPY --from=builder /build/.venv /vlibrary_inference/.venv

# 复制应用代码
COPY ./app app/

# 设置环境变量
ENV PATH="/vlibrary_inference/.venv/bin:$PATH"
ENV PYTHONPATH="/vlibrary_inference/.venv/bin/python3"
ENV PYTHONUNBUFFERED=1

# 暴露端口
EXPOSE 8083

# 启动命令
# CMD ["uv", "run", "python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8083"]