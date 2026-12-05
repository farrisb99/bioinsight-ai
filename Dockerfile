FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MLFLOW_ENABLE_TELEMETRY=false MLFLOW_DISABLE_AGENT_HINT=1
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt && useradd --create-home --uid 10001 appuser && install -d -o appuser -g appuser /app/data
COPY bioinsight ./bioinsight
COPY .streamlit/config.toml ./.streamlit/config.toml
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=3s --start-period=30s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=2)"

FROM base AS demo
COPY portfolio_demo.py ./
USER appuser
CMD ["python", "-m", "streamlit", "run", "portfolio_demo.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]

FROM base AS full
COPY requirements-agent.txt requirements-mlops.txt ./
RUN pip install --no-cache-dir -r requirements-agent.txt -r requirements-mlops.txt
COPY app.py ./
USER appuser
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
