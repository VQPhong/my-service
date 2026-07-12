# ──────────────────────────────────────────────
# Stage 1: builder - cài package có C extension
# ──────────────────────────────────────────────
FROM python:3.10-slim-bookworm AS builder

WORKDIR /build

RUN echo 'Acquire::http::Pipeline-Depth 0;\nAcquire::http::No-Cache true;\nAcquire::BrokenProxy true;\n' \
    > /etc/apt/apt.conf.d/99fixbadproxy

# Không chạy apt-get upgrade để tránh tải thêm package không cần thiết
RUN apt-get update -o Acquire::CompressionTypes::Order::=gz \
                   -o Acquire::Retries=5 \
                   -o Acquire::http::No-Cache=True \
    && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        git \
        unixodbc-dev \
    && rm -rf /var/lib/apt/lists/*

COPY app_modules/ppe_camera/requirements.txt .

# Cài CPU-only torch TRƯỚC requirements.txt để ultralytics không kéo bản CUDA (~2.5GB)
RUN pip install \
        --trusted-host pypi.org \
        --trusted-host files.pythonhosted.org \
        --trusted-host download.pytorch.org \
        --trusted-host download-r2.pytorch.org \
        --default-timeout=120 \
        --disable-pip-version-check \
        --no-cache-dir \
        torch==2.4.1+cpu torchvision==0.19.1+cpu \
        --index-url https://download.pytorch.org/whl/cpu

RUN pip install \
        --trusted-host pypi.org \
        --trusted-host files.pythonhosted.org \
        --default-timeout=60 \
        --disable-pip-version-check \
        --no-cache-dir \
        -r requirements.txt

# Gỡ các package chỉ dùng khi train YOLO - không cần ở inference
RUN pip uninstall -y matplotlib pandas seaborn 2>/dev/null || true


# ──────────────────────────────────────────────
# Stage 2: runtime - chỉ giữ những gì cần thiết
# ──────────────────────────────────────────────
FROM python:3.10-slim-bookworm AS runtime

WORKDIR /my-servicey-service

# Không chạy apt-get upgrade để tránh tải thêm package không cần thiết.
# ffmpeg/libavcodec-extra không cần vì SAVE_VIDEO=False và opencv-headless bundle FFMPEG nội bộ.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        unixodbc \
        curl \
        gnupg2 \
    && curl -fsSL https://packages.microsoft.com/keys/microsoft.asc \
        | gpg --dearmor -o /usr/share/keyrings/microsoft-prod.gpg \
    && echo "deb [arch=amd64 signed-by=/usr/share/keyrings/microsoft-prod.gpg] https://packages.microsoft.com/debian/12/prod bookworm main" \
        > /etc/apt/sources.list.d/mssql-release.list \
    && apt-get update \
    && ACCEPT_EULA=Y apt-get install -y --no-install-recommends msodbcsql17 \
    && rm -rf /var/lib/apt/lists/*

# Copy Python packages từ builder
COPY --from=builder /usr/local/lib/python3.10/site-packages \
                    /usr/local/lib/python3.10/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy source code
COPY app_modules ./app_modules
COPY shared ./shared

ENV PYTHONPATH=/my-servicey-service

EXPOSE 17003

CMD ["uvicorn", "app_modules.ppe_camera.main:app", "--host", "0.0.0.0", "--port", "17003"]
