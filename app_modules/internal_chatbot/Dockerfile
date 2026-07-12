FROM python:3.10-slim AS runtime

WORKDIR /my-servicey-service

RUN echo 'Acquire::http::Pipeline-Depth 0;\nAcquire::http::No-Cache true;\nAcquire::BrokenProxy true;\n' > /etc/apt/apt.conf.d/99fixbadproxy

# Install required libraries
RUN rm -rf /var/lib/apt/lists/* && \
    apt-get clean && \
    apt-get update -o Acquire::CompressionTypes::Order::=gz -o Acquire::Retries=5 -o Acquire::http::No-Cache=True && \
    apt-get install -y --no-install-recommends \
        build-essential \
        git \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY app_modules/internal_chatbot/requirements.txt ./requirements.txt

RUN pip install \
        --trusted-host pypi.org \
        --trusted-host files.pythonhosted.org \
        --default-timeout=60 \
        --disable-pip-version-check \
        --no-cache-dir \
        -r requirements.txt

# Copy source
COPY app_modules ./app_modules
COPY shared ./shared

ENV PYTHONPATH=/my-servicey-service

EXPOSE 17006

CMD ["uvicorn", "app_modules.internal_chatbot.main:app", "--host", "0.0.0.0", "--port", "17006"]
