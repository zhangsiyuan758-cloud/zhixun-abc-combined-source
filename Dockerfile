FROM python:3.12.16-slim-bookworm@sha256:1475c4f5b6bcb7d35e57661d6f5d7429ec4041275633c15f2b49350ac898276d

# 平台运行时环境：单进程、无 GPU、只读挂载 /model。
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=4 \
    OPENBLAS_NUM_THREADS=4 \
    MKL_NUM_THREADS=4 \
    LANG=C.UTF-8

# 官方 Harness SDK 1.0.5。下载后放在 sdk/contest-harness-sdk-1.0.5.tar.gz，
# SHA-256 必须为 bb5c616081de975d8f932a20cc00fd489e701e7585b69fdb52982bd669a305e6。
COPY sdk/contest-harness-sdk-1.0.5.tar.gz /opt/sdk/contest-harness-sdk-1.0.5.tar.gz

RUN python3 -m pip install --no-cache-dir "numpy==2.5.5" "swanlab==0.10.6" \
 && python3 -m pip install --no-cache-dir --no-deps /opt/sdk/contest-harness-sdk-1.0.5.tar.gz \
 && rm -rf /opt/sdk /root/.cache

# 三任务实现。app/contest_submission.py 按 dataset_key 分发到 app/a、app/b、app/c。
COPY app/ /app/

WORKDIR /app
USER 65534:65534
ENTRYPOINT ["python3", "/app/harness.py"]
