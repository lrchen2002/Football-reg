"""
Build the two search indexes used by hybrid retrieval:

  1. Dense index  - Qdrant collection with the bge-m3 vectors from embed_passages.py.
     Every point carries the passage text, URL and its row identifiers
     (player_ids, club_ids, competition_ids, season, game_id) as payload,
     so search can be filtered by ID (needed for hybrid SQL + retrieval).
  2. Keyword index - BM25 full-text index in a separate DuckDB file
     (data/search.duckdb). Catches exact names that vectors can miss.

Usage (Qdrant must be running):
    python build_index.py
    python build_index.py --skip-fts       # only Qdrant
    python build_index.py --skip-qdrant    # only BM25
Only finished embedding chunks are indexed, so this can be run on partial
embeddings for testing and simply re-run once embedding has finished.
"""
import argparse
import json
import os
import time
from pathlib import Path

import duckdb
import numpy as np
from qdrant_client import QdrantClient, models

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION = os.getenv("QDRANT_COLLECTION", "passages")


def to_payload(doc_id, ptype, title, url, text, metadata_json):
    """Flatten the per-type metadata into the same filterable fields for every passage."""
    meta = json.loads(metadata_json)

    player_ids = set(meta.get("player_ids") or [])
    if meta.get("player_id") is not None:
        player_ids.add(meta["player_id"])

    club_ids = set(meta.get("club_ids") or [])
    for key in ("club_id", "home_club_id", "away_club_id"):
        if meta.get(key) is not None:
            club_ids.add(meta[key])

    competition_ids = set(meta.get("competition_ids") or [])
    if meta.get("competition_id"):
        competition_ids.add(meta["competition_id"])

    payload = {
        "doc_id": doc_id, "type": ptype, "title": title, "url": url, "text": text,
        "player_ids": sorted(player_ids),
        "club_ids": sorted(club_ids),
        "competition_ids": sorted(competition_ids),
    }
    for key in ("season", "game_id", "date", "active"):
        if meta.get(key) is not None:
            payload[key] = meta[key]
    return payload


def build_qdrant(passages_path, embed_dir):
    chunks = sorted(Path(embed_dir).glob("chunk_*.json"))
    chunks = [c for c in chunks if c.with_suffix(".npy").exists()]
    if not chunks:
        raise SystemExit(f"No embedding chunks in {embed_dir}; run embed_passages.py first")

    print("Reading passages ...")
    rows = duckdb.sql(
        f"SELECT doc_id, type, title, url, text, metadata FROM '{Path(passages_path).as_posix()}'"
    ).fetchall()
    by_id = {r[0]: r for r in rows}

    client = QdrantClient(url=QDRANT_URL, timeout=120)
    dim = np.load(chunks[0].with_suffix(".npy")).shape[1]
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        COLLECTION,
        vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        # int8 quantization: ~4x less memory, re-scored with full vectors
        quantization_config=models.ScalarQuantization(
            scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8, always_ram=True)
        ),
    )

    # Indexes on the fields we filter by.
    for field, schema in [
        ("type", models.PayloadSchemaType.KEYWORD),
        ("player_ids", models.PayloadSchemaType.INTEGER),
        ("club_ids", models.PayloadSchemaType.INTEGER),
        ("competition_ids", models.PayloadSchemaType.KEYWORD),
        ("season", models.PayloadSchemaType.INTEGER),
        ("game_id", models.PayloadSchemaType.INTEGER),
    ]:
        client.create_payload_index(COLLECTION, field_name=field, field_schema=schema)

    print(f"Uploading {len(chunks)} chunks to Qdrant collection '{COLLECTION}' ...")
    next_id = 0
    for chunk in chunks:
        t0 = time.time()
        doc_ids = json.loads(chunk.read_text(encoding="utf-8"))
        vectors = np.load(chunk.with_suffix(".npy")).astype(np.float32)
        payloads = [to_payload(*by_id[d]) for d in doc_ids]
        client.upload_collection(
            COLLECTION, vectors=vectors, payload=payloads,
            ids=range(next_id, next_id + len(doc_ids)), batch_size=256, wait=True,
        )
        next_id += len(doc_ids)
        print(f"  {chunk.name}: {len(doc_ids):,} points ({time.time() - t0:.1f}s)")

    count = client.count(COLLECTION, exact=True).count
    print(f"Qdrant: {count:,} points indexed (of {len(rows):,} passages)")
    if count < len(rows):
        print("  (embedding not finished yet - re-run this script when it is)")


def build_fts(passages_path, search_db):
    search_db = Path(search_db)
    if search_db.exists():
        search_db.unlink()
    print(f"Building BM25 index in {search_db} ...")
    t0 = time.time()
    con = duckdb.connect(str(search_db))
    con.execute("INSTALL fts")
    con.execute("LOAD fts")
    con.execute(
        "CREATE TABLE passages AS SELECT doc_id, type, title, url, text, metadata "
        f"FROM '{Path(passages_path).as_posix()}'"
    )
    # strip_accents: 'Mbappe' matches 'Mbappé'; English stemming and stopwords.
    con.execute("""
        PRAGMA create_fts_index('passages', 'doc_id', 'title', 'text',
                                stemmer='english', stopwords='english',
                                strip_accents=1, lower=1, overwrite=1)
    """)
    n = con.execute("SELECT COUNT(*) FROM passages").fetchone()[0]
    con.close()
    print(f"BM25: {n:,} passages indexed ({time.time() - t0:.0f}s)")


def main():
    ap = argparse.ArgumentParser(description="Build Qdrant + BM25 indexes")
    ap.add_argument("--passages", default=os.getenv("PASSAGES_PATH", "data/passages.parquet"))
    ap.add_argument("--embeddings", default=os.getenv("EMBED_DIR", "data/embeddings"))
    ap.add_argument("--search-db", default=os.getenv("SEARCH_DB_PATH", "data/search.duckdb"))
    ap.add_argument("--skip-qdrant", action="store_true")
    ap.add_argument("--skip-fts", action="store_true")
    args = ap.parse_args()

    if not args.skip_fts:
        build_fts(args.passages, args.search_db)
    if not args.skip_qdrant:
        build_qdrant(args.passages, args.embeddings)


if __name__ == "__main__":
    main()
