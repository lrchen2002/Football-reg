FROM python:3.13-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-install DuckDB's full-text-search extension into the image,
# so the app can LOAD it at runtime without internet access.
RUN python -c "import duckdb; duckdb.connect().execute('INSTALL fts')"

COPY *.py ./

EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
