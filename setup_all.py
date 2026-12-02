"""
One-time setup, run inside Docker (or locally):
    docker compose --profile setup run --rm setup

Steps (each is skipped when its output already exists, so it can be re-run safely):
  1. wait for Ollama and Qdrant
  2. download the models (qwen2.5:7b, bge-m3) into Ollama
  3. load the Transfermarkt CSVs from data/raw into DuckDB       (load_duckdb.py)
  4. turn the database into citable passages                     (build_passages.py)
  5. build the BM25 index                                        (build_index.py --skip-qdrant)
  6. embed all passages (resumable)                              (embed_passages.py)
  7. upload the vectors to Qdrant                                (build_index.py --skip-fts)
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
QDRANT_URL = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
MODELS = [os.getenv("LLM_MODEL", "qwen2.5:7b"), os.getenv("EMBED_MODEL", "bge-m3")]
DUCKDB_PATH = Path(os.getenv("DUCKDB_PATH", "data/football.duckdb"))
PASSAGES_PATH = Path(os.getenv("PASSAGES_PATH", "data/passages.parquet"))
SEARCH_DB_PATH = Path(os.getenv("SEARCH_DB_PATH", "data/search.duckdb"))
COLLECTION = os.getenv("QDRANT_COLLECTION", "passages")


def step(title):
    print(f"\n=== {title} ===", flush=True)


def run(*args):
    subprocess.run([sys.executable, *args], check=True)


def wait_for(url, name, seconds=180):
    for _ in range(seconds):
        try:
            requests.get(url, timeout=3)
            print(f"{name} is up")
            return
        except requests.RequestException:
            time.sleep(1)
    sys.exit(f"{name} did not start at {url}")


def passage_count():
    import duckdb
    return duckdb.sql(f"SELECT COUNT(*) FROM '{PASSAGES_PATH.as_posix()}'").fetchall()[0][0]


def qdrant_count():
    r = requests.post(f"{QDRANT_URL}/collections/{COLLECTION}/points/count", json={"exact": True}, timeout=30)
    return r.json()["result"]["count"] if r.ok else 0


def main():
    step("1. Waiting for services")
    wait_for(f"{OLLAMA_URL}/api/tags", "Ollama")
    wait_for(f"{QDRANT_URL}/collections", "Qdrant")

    step("2. Models")
    have = {m["name"] for m in requests.get(f"{OLLAMA_URL}/api/tags", timeout=10).json().get("models", [])}
    for model in MODELS:
        if model in have or f"{model}:latest" in have:
            print(f"{model} already downloaded")
            continue
        print(f"downloading {model} (several GB, can take a few minutes) ...", flush=True)
        r = requests.post(f"{OLLAMA_URL}/api/pull", json={"model": model, "stream": False}, timeout=3600)
        r.raise_for_status()
        print(f"{model}: {r.json().get('status')}")

    step("3. Database")
    if DUCKDB_PATH.exists():
        print(f"{DUCKDB_PATH} exists, skipping")
    else:
        if not list(Path("data/raw").glob("*.csv")):
            sys.exit("No CSV files in data/raw - run download_data.sh on the host first")
        run("load_duckdb.py")

    step("4. Passages")
    if PASSAGES_PATH.exists():
        print(f"{PASSAGES_PATH} exists, skipping")
    else:
        run("build_passages.py")

    step("5. BM25 index")
    if SEARCH_DB_PATH.exists():
        print(f"{SEARCH_DB_PATH} exists, skipping")
    else:
        run("build_index.py", "--skip-qdrant")

    step("6. Embeddings (resumable)")
    run("embed_passages.py", "--batch-size", "64")

    step("7. Vector index")
    total = passage_count()
    if qdrant_count() == total:
        print(f"Qdrant already has all {total:,} passages, skipping")
    else:
        run("build_index.py", "--skip-fts")

    print("\nSetup complete. Start the app with:  docker compose up -d")


if __name__ == "__main__":
    main()
