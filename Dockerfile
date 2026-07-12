# Stage 1: Get CUDA + cuDNN libraries
FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04 AS cuda-libs

# Stage 2: Build on working Python image
FROM python:3.10-bookworm

# Copy CUDA + cuDNN runtime libraries from nvidia image
COPY --from=cuda-libs /usr/local/cuda/lib64/libcudart.so* /usr/local/cuda/lib64/
COPY --from=cuda-libs /usr/local/cuda/lib64/libcublas.so* /usr/local/cuda/lib64/
COPY --from=cuda-libs /usr/local/cuda/lib64/libcublasLt.so* /usr/local/cuda/lib64/
COPY --from=cuda-libs /usr/lib/x86_64-linux-gnu/libcudnn* /usr/lib/x86_64-linux-gnu/

# Create symlinks (COPY loses symlinks, PaddlePaddle needs libcudnn.so / libcublas.so)
RUN ln -sf /usr/lib/x86_64-linux-gnu/libcudnn.so.8 /usr/lib/x86_64-linux-gnu/libcudnn.so \
    && ln -sf /usr/local/cuda/lib64/libcudart.so.11.0 /usr/local/cuda/lib64/libcudart.so \
    && ln -sf /usr/local/cuda/lib64/libcublas.so.11 /usr/local/cuda/lib64/libcublas.so \
    && ln -sf /usr/local/cuda/lib64/libcublasLt.so.11 /usr/local/cuda/lib64/libcublasLt.so \
    && echo "/usr/local/cuda/lib64" > /etc/ld.so.conf.d/cuda.conf \
    && ldconfig

ENV LD_LIBRARY_PATH="/usr/local/cuda/lib64"

# Python optimization
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# ── Install dependencies first (better cache) ────────────────────
COPY my-servicey-service/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Install shared ocr_core library ──────────────────────────────
# Build context is python/ (parent directory)
# so both ocr_core/ and my-servicey-service/ are accessible
COPY ocr_core/ /app/ocr_core/
RUN pip install --no-cache-dir -e /app/ocr_core \
    && pip install --no-cache-dir --force-reinstall --no-deps opencv-python-headless==4.9.0.80

# Pre-download PaddleOCR models for Japanese, English, Vietnamese
ENV PADDLEOCR_HOME=/opt/paddleocr

RUN mkdir -p $PADDLEOCR_HOME/whl/det/ml/Multilingual_PP-OCRv3_det_infer \
             $PADDLEOCR_HOME/whl/det/en/en_PP-OCRv3_det_infer \
             $PADDLEOCR_HOME/whl/rec/japan/japan_PP-OCRv4_rec_infer \
             $PADDLEOCR_HOME/whl/rec/en/en_PP-OCRv3_rec_infer \
             $PADDLEOCR_HOME/whl/rec/en/en_PP-OCRv4_rec_infer \
             $PADDLEOCR_HOME/whl/rec/latin/latin_PP-OCRv3_rec_infer \
             $PADDLEOCR_HOME/whl/cls/ch_ppocr_mobile_v2.0_cls_infer \
    && wget -q --no-check-certificate -O /tmp/det_ml.tar https://paddleocr.bj.bcebos.com/PP-OCRv3/multilingual/Multilingual_PP-OCRv3_det_infer.tar \
    && tar -xf /tmp/det_ml.tar -C $PADDLEOCR_HOME/whl/det/ml/Multilingual_PP-OCRv3_det_infer --strip-components=1 \
    && wget -q --no-check-certificate -O /tmp/det_en.tar https://paddleocr.bj.bcebos.com/PP-OCRv3/english/en_PP-OCRv3_det_infer.tar \
    && tar -xf /tmp/det_en.tar -C $PADDLEOCR_HOME/whl/det/en/en_PP-OCRv3_det_infer --strip-components=1 \
    && wget -q --no-check-certificate -O /tmp/rec_jp.tar https://paddleocr.bj.bcebos.com/PP-OCRv4/multilingual/japan_PP-OCRv4_rec_infer.tar \
    && tar -xf /tmp/rec_jp.tar -C $PADDLEOCR_HOME/whl/rec/japan/japan_PP-OCRv4_rec_infer --strip-components=1 \
    && wget -q --no-check-certificate -O /tmp/rec_en_v3.tar https://paddleocr.bj.bcebos.com/PP-OCRv3/english/en_PP-OCRv3_rec_infer.tar \
    && tar -xf /tmp/rec_en_v3.tar -C $PADDLEOCR_HOME/whl/rec/en/en_PP-OCRv3_rec_infer --strip-components=1 \
    && wget -q --no-check-certificate -O /tmp/rec_en_v4.tar https://paddleocr.bj.bcebos.com/PP-OCRv4/english/en_PP-OCRv4_rec_infer.tar \
    && tar -xf /tmp/rec_en_v4.tar -C $PADDLEOCR_HOME/whl/rec/en/en_PP-OCRv4_rec_infer --strip-components=1 \
    && wget -q --no-check-certificate -O /tmp/rec_latin.tar https://paddleocr.bj.bcebos.com/PP-OCRv3/multilingual/latin_PP-OCRv3_rec_infer.tar \
    && tar -xf /tmp/rec_latin.tar -C $PADDLEOCR_HOME/whl/rec/latin/latin_PP-OCRv3_rec_infer --strip-components=1 \
    && wget -q --no-check-certificate -O /tmp/cls.tar https://paddleocr.bj.bcebos.com/dygraph_v2.0/ch/ch_ppocr_mobile_v2.0_cls_infer.tar \
    && tar -xf /tmp/cls.tar -C $PADDLEOCR_HOME/whl/cls/ch_ppocr_mobile_v2.0_cls_infer --strip-components=1 \
    && rm -f /tmp/*.tar

# Copy app code
COPY my-servicey-service/app/ app/
# Copy shared modules (services, schemas, utils)
COPY my-servicey-service/shared/ shared/

# Create non-root user for security
RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p app/results \
    && chown -R appuser:appuser /app /opt/paddleocr \
    && ln -s /opt/paddleocr /home/appuser/.paddleocr

USER appuser

ENV OCR_INPUT_LANG=jpn,vie,eng

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD python -c "import httpx; httpx.get('http://localhost:8000/health', timeout=5).raise_for_status()"

CMD ["uvicorn", "app.unified_main:app", "--host", "0.0.0.0", "--port", "8000"]
