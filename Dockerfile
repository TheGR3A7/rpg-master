FROM python:3.12-slim
RUN useradd --create-home app && mkdir -p /home/app/.cache/fastembed && chown -R app /home/app
WORKDIR /app
# Сначала зависимости: этот слой пересобирается только при изменении requirements.txt
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
USER app
EXPOSE 8000
CMD ["sh", "-c", "python -m scripts.index && uvicorn app.api:app --host 0.0.0.0 --port 8000"]
