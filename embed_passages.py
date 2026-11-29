"""
Embed every passage with a local embedding model served by Ollama (bge-m3).

Embeddings are saved in chunks, so the job can be stopped and resumed
(already finished chunks are skipped). The saved vectors are reused by the
indexing step and can be copied to the GCP server instead of recomputing.

Usage:
    python embed_passages.py                  # all passages
    python embed_passages.py --limit 2000     # quick test on the first 2,000
Output:
    data/embeddings/chunk_00000.npy   float16 vectors, one row per passage
    data/embeddings/chunk_00000.json  the doc_ids for those rows, same order
"""
import argparse
import json
import os
import time
from pathlib import Path

import duckdb
import numpy as np
import requests

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")


def embed_batch(session, texts, retries=3):
    """Send one batch to Ollama and return a float32 array (batch, dim)."""
    for attempt in range(1, retries + 1):
        try:
            r = session.post(
                f"{OLLAMA_URL}/api/embed",
                json={"model": EMBED_MODEL, "input": texts, "truncate": True},
                timeout=300,
            )
            r.raise_for_status()
            return np.asarray(r.json()["embeddings"], dtype=np.float32)
        except Exception as e:  # network hiccup or model reload: wait and retry
            if attempt == retries:
                raise
            print(f"    batch failed ({e}); retrying in {5 * attempt}s ...")
            time.sleep(5 * attempt)


def main():
    ap = argparse.ArgumentParser(description="Embed passages with Ollama")
    ap.add_argument("--passages", default=os.getenv("PASSAGES_PATH", "data/passages.parquet"))
    ap.add_argument("--out", default=os.getenv("EMBED_DIR", "data/embeddings"))
    ap.add_argument("--chunk-size", type=int, default=10_000, help="passages per saved chunk")
    ap.add_argument("--batch-size", type=int, default=32, help="passages per Ollama request")
    ap.add_argument("--limit", type=int, default=None, help="only embed the first N passages (testing)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    sql = f"SELECT doc_id, text FROM '{Path(args.passages).as_posix()}'"
    if args.limit:
        sql += f" LIMIT {args.limit}"
    rows = duckdb.sql(sql).fetchall()
    total = len(rows)
    n_chunks = (total + args.chunk_size - 1) // args.chunk_size
    print(f"{total:,} passages -> {n_chunks} chunks of up to {args.chunk_size:,} (model: {EMBED_MODEL})")

    session = requests.Session()
    start = time.time()
    done_now = 0

    for c in range(n_chunks):
        vec_path = out / f"chunk_{c:05d}.npy"
        ids_path = out / f"chunk_{c:05d}.json"
        chunk = rows[c * args.chunk_size:(c + 1) * args.chunk_size]
        if vec_path.exists() and ids_path.exists():
            saved_ids = json.loads(ids_path.read_text(encoding="utf-8"))
            if saved_ids == [doc_id for doc_id, _ in chunk]:
                print(f"  chunk {c + 1}/{n_chunks} already done, skipping")
                continue
            print(f"  chunk {c + 1}/{n_chunks} exists but does not match (e.g. from a --limit test); redoing")
        vectors = []
        for b in range(0, len(chunk), args.batch_size):
            batch = chunk[b:b + args.batch_size]
            vectors.append(embed_batch(session, [text for _, text in batch]))
            done_now += len(batch)

            if (b // args.batch_size) % 20 == 0:
                elapsed = time.time() - start
                rate = done_now / elapsed if elapsed else 0
                remaining = total - (c * args.chunk_size + b + len(batch))
                eta = remaining / rate / 60 if rate else float("nan")
                print(f"  chunk {c + 1}/{n_chunks}: {b + len(batch):,}/{len(chunk):,}  "
                      f"{rate:.0f} passages/s  ~{eta:.0f} min left", flush=True)

        # Save vectors and ids together; write ids last so a half-written
        # chunk is never mistaken for a finished one.
        np.save(vec_path, np.vstack(vectors).astype(np.float16))
        ids_path.write_text(json.dumps([doc_id for doc_id, _ in chunk]), encoding="utf-8")

    dim = np.load(next(out.glob("chunk_*.npy"))).shape[1]
    print(f"\nDone: {total:,} passages, dimension {dim}, {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
