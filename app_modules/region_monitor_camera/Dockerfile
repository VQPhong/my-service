FROM python:3.10-slim AS runtime

WORKDIR /my-servicey-service

RUN echo 'Acquire::http::Pipeline-Depth 0;\nAcquire::http::No-Cache true;\nAcquire::BrokenProxy true;\n' > /etc/apt/apt.conf.d/99fixbadproxy

# Install required libraries
RUN rm -rf /var/lib/apt/lists/* && \
    apt-get clean && \
    apt-get update -o Acquire::CompressionTypes::Order::=gz -o Acquire::Retries=5 -o Acquire::http::No-Cache=True && \
    apt-get install -y --no-install-recommends \
        poppler-utils \
        libpoppler-cpp-dev \
        build-essential \
        cmake \
        git \
        libgtk2.0-dev \
        libjpeg-dev \
        libpng-dev \
        libtiff-dev \
        libavcodec-dev \
        libavformat-dev \
        libswscale-dev \
        libgl1 \
        python3-pip \
        ffmpeg libavcodec-extra\
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY app_modules/ppe_camera/requirements.txt ./requirements.txt

RUN pip install \
        --trusted-host pypi.org \
        --trusted-host files.pythonhosted.org \
        --default-timeout=60 \
        --disable-pip-version-check \
        --no-cache-dir \
        -r requirements.txt \
    && pip install \
        --trusted-host pypi.org \
        --trusted-host files.pythonhosted.org \
        --default-timeout=60 \
        --disable-pip-version-check \
        --no-cache-dir \
        opencv-python-headless==4.10.0.84

# Copy source
COPY app_modules ./app_modules
COPY shared ./shared

# Copy assets
COPY assets ./assets

ENV PYTHONPATH=/my-servicey-service

EXPOSE 17003

CMD ["uvicorn", "app_modules.ppe_camera.main:app", "--host", "0.0.0.0", "--port", "17003"]