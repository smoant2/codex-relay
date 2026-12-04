# chatgpt-sub/relay — образ для Render (free web service) / Railway / Koyeb.
# Render сам задаёт $PORT, поэтому слушаем его, а не фиксированный 7860.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=10000

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir -r requirements.txt

COPY app.py ./

EXPOSE 10000

# access-log выключен: URL запросов может содержать code/state, токены в лог не нужны.
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-10000} --no-access-log --timeout-keep-alive 75 --proxy-headers"]
