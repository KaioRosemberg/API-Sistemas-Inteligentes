FROM python:3.12-slim-bookworm

WORKDIR /app
ENV PYTHONUNBUFFERED=1 OMP_THREAD_LIMIT=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY 1_requirements.txt ./
RUN python -m pip install --no-cache-dir -r 1_requirements.txt

COPY 1_servidor_api_imagem.py 1_extrair_features.py baixar_imagem.py 1_ArvoreDecisao.joblib ./
COPY classificar_imagem.py MobileNetV2_regional_robusto.tflite ./
COPY 1_tessdata/ ./1_tessdata/

CMD ["sh", "-c", "exec python -m uvicorn 1_servidor_api_imagem:app --host 0.0.0.0 --port ${PORT:-10000}"]
