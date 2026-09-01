# Mini Claude eval 镜像 —— 在容器内跑 benchmark（Aider Polyglot / SWE-bench）
# 任务生成的不可信代码只在容器内执行；--rm 一次性，宿主安全
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . /app
RUN pip install --no-cache-dir -e /app datasets swebench

ENTRYPOINT ["python", "-m", "mini_claude.eval"]
