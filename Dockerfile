# Runs the Streamlit app. Works on Hugging Face Spaces (Docker SDK, port 7860) or any Docker host.
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml .
COPY src ./src
COPY app ./app
COPY data/raw/online_retail_ii.parquet ./data/raw/online_retail_ii.parquet
RUN pip install --no-cache-dir -e . && python -m analyst.etl.run

# Hugging Face Spaces runs containers as a non-root user
RUN useradd -m appuser && chown -R appuser /app
USER appuser

EXPOSE 7860
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]
