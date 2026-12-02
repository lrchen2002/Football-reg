"""
Hybrid retrieval: dense vectors (Qdrant, bge-m3) + BM25 keywords (DuckDB),
merged with Reciprocal Rank Fusion (RRF).

Filters restrict results to specific records by ID, e.g.
    {"player_ids": [8198], "season": 2023, "type": "match"}
which is how hybrid questions reuse IDs found by SQL.

Quick test from the command line:
    python retrieve.py "Klose goals for Lazio in 2013/14"
    python retrieve.py "Arsenal vs Tottenham" --type match
"""
import argparse
import json
import os
import re
import time

import duckdb
import requests
from qdrant_client import QdrantClient, models

QDRANT_URL = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
COLLECTION = os.getenv("QDRANT_COLLECTION", "passages")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
SEARCH_DB = os.getenv("SEARCH_DB_PATH", "data/search.duckdb")

RRF_K = 60  # standard RRF constant

BM25_SQL = """
SELECT doc_id, score FROM (
    SELECT doc_id, fts_main_passages.match_bm25(doc_id, ?) AS score FROM passages
) WHERE score IS NOT NULL
ORDER BY score DESC
LIMIT ?
"""


SEASON_LONG = re.compile(r"(?<!\d)((?:19|20)\d{2})\s*[/\-–]\s*((?:19|20)?\d{2})(?!\d)")
SEASON_SHORT = re.compile(r"(?<![\d/])(\d{2})/(\d{2})(?![\d/])")
YEAR = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")


MAX_SEASON = 2030  # open ranges ("since 2013/14") end here; SQL clips to the latest season in the data
SINCE = re.compile(r"\b(?:since|from|after|starting(?: in| from)?)\s+(?:the\s+)?$", re.I)


def season_spec(query):
    """Seasons mentioned in a question, as (season ids, ambiguous bare years).

    '2019/20', '2019-20', '2019/2020', '19/20'      -> [2019]
    'since 2013/14', 'from 2013/14'                -> 2013 .. MAX_SEASON
    'between 2015/16 and 2018/19', 'from X to Y'   -> 2015 .. 2018
    a bare year '2014' is ambiguous (European season or calendar year) -> [2013, 2014]
    """
    mentions = []
    for m in SEASON_LONG.finditer(query):
        start, end = m.groups()
        if (int(start) + 1) % 100 == int(end[-2:]):
            mentions.append((m.start(), int(start)))
    for m in SEASON_SHORT.finditer(query):
        start, end = m.groups()
        if (int(start) + 1) % 100 == int(end):
            mentions.append((m.start(), 2000 + int(start)))
    bare = not mentions
    if bare:
        mentions = [(m.start(), int(m.group(1))) for m in YEAR.finditer(query)]
    if not mentions:
        return [], []
    mentions.sort()

    # closed range: "between A and B", "from A to B"
    if len(mentions) == 2 and re.search(r"\b(?:between|from)\b", query[:mentions[0][0]], re.I) \
            and re.search(r"\b(?:and|to|until|till)\b|[-–]", query[mentions[0][0]:mentions[1][0]], re.I):
        a, b = sorted(s for _, s in mentions)
        return list(range(a - 1 if bare else a, b + 1)), []

    seasons, ambiguous = set(), []
    for pos, season in mentions:
        if SINCE.search(query[max(0, pos - 25):pos]):
            seasons |= set(range(season - 1 if bare else season, MAX_SEASON + 1))
        elif bare:
            seasons |= {season - 1, season}
            ambiguous.append(season)
        else:
            seasons.add(season)
    return sorted(seasons), sorted(set(ambiguous))


def seasons_in_query(query):
    return set(season_spec(query)[0])


def season_text(seasons):
    """[2013, ..., 2030] -> 'since 2013/14'; [2015, 2016, 2017] -> 'from 2015/16 to 2017/18'."""
    seasons = sorted(seasons)
    if not seasons:
        return ""
    label = lambda x: f"{x}/{(x + 1) % 100:02d}"
    if len(seasons) >= 3 and seasons == list(range(seasons[0], seasons[-1] + 1)):
        if seasons[-1] >= MAX_SEASON:
            return f"since {label(seasons[0])}"
        return f"from {label(seasons[0])} to {label(seasons[-1])}"
    return ", ".join(label(x) for x in seasons)


def build_filter(filters, seasons=None):
    """{'player_ids': [1, 2], 'season': 2023, 'type': 'match'} -> Qdrant Filter.

    seasons: keep passages from these seasons, plus passages that have no season
    at all (profiles, transfer histories, clubs).
    """
    should = None
    if seasons:
        should = [
            models.FieldCondition(key="season", match=models.MatchAny(any=sorted(seasons))),
            models.IsEmptyCondition(is_empty=models.PayloadField(key="season")),
        ]
    if not filters:
        return models.Filter(should=should) if should else None
    must = []
    for key, value in filters.items():
        if value is None:
            continue
        if isinstance(value, (list, tuple, set)):
            must.append(models.FieldCondition(key=key, match=models.MatchAny(any=list(value))))
        else:
            must.append(models.FieldCondition(key=key, match=models.MatchValue(value=value)))
    if not must and not should:
        return None
    return models.Filter(must=must or None, should=should)


def matches_filters(row_meta, row_type, filters, seasons=None):
    """Apply the same filters to a BM25 hit (BM25 itself cannot filter)."""
    if not filters and not seasons:
        return True
    meta = json.loads(row_meta)
    if seasons and meta.get("season") is not None and meta["season"] not in seasons:
        return False
    if not filters:
        return True
    fields = {
        "type": row_type,
        "season": meta.get("season"),
        "game_id": meta.get("game_id"),
        "player_ids": set(meta.get("player_ids") or [])
        | ({meta["player_id"]} if meta.get("player_id") is not None else set()),
        "club_ids": set(meta.get("club_ids") or [])
        | {meta[k] for k in ("club_id", "home_club_id", "away_club_id") if meta.get(k) is not None},
        "competition_ids": set(meta.get("competition_ids") or [])
        | ({meta["competition_id"]} if meta.get("competition_id") else set()),
    }
    for key, wanted in filters.items():
        if wanted is None:
            continue
        have = fields.get(key)
        if isinstance(have, set):
            wanted_set = set(wanted) if isinstance(wanted, (list, tuple, set)) else {wanted}
            if not have & wanted_set:
                return False
        else:
            wanted_set = set(wanted) if isinstance(wanted, (list, tuple, set)) else {wanted}
            if have not in wanted_set:
                return False
    return True


class Retriever:
    def __init__(self):
        self.qdrant = QdrantClient(url=QDRANT_URL, timeout=30)
        self.db = duckdb.connect(SEARCH_DB, read_only=True)
        self.db.execute("LOAD fts")
        self.http = requests.Session()
        # (each query below uses its own cursor, so the retriever is safe to share
        #  between Streamlit sessions running in different threads)

    def embed(self, text):
        r = self.http.post(f"{OLLAMA_URL}/api/embed",
                           json={"model": EMBED_MODEL, "input": [text], "truncate": True,
                                 "keep_alive": "24h"}, timeout=300)
        r.raise_for_status()
        return r.json()["embeddings"][0]

    def dense(self, query_vector, limit, filters=None, seasons=None):
        points = self.qdrant.query_points(
            COLLECTION, query=query_vector, limit=limit,
            query_filter=build_filter(filters, seasons), with_payload=["doc_id"],
        ).points
        return [p.payload["doc_id"] for p in points]

    def bm25(self, query, limit, filters=None, seasons=None):
        # Fetch extra candidates when filtering, because filters are applied afterwards.
        filtering = bool(filters or seasons)
        fetch = limit * 20 if filtering else limit
        hits = [d for d, _ in self.db.cursor().execute(BM25_SQL, [query, fetch]).fetchall()]
        if not filtering or not hits:
            return hits[:limit]
        meta = {
            d: (t, m) for d, t, m in self.db.cursor().execute(
                "SELECT doc_id, type, metadata FROM passages WHERE doc_id IN (SELECT unnest(?))", [hits]
            ).fetchall()
        }
        return [d for d in hits
                if d in meta and matches_filters(meta[d][1], meta[d][0], filters, seasons)][:limit]

    def search(self, query, k=6, filters=None, candidates=30):
        """Return the top-k passages as dicts, best first.

        If the question names a season and no explicit season filter is given,
        passages from other seasons are excluded (the LLM cannot reliably tell
        near-identical passages for 2019/20 and 2020/21 apart).
        """
        timings = {}
        seasons = None if (filters and "season" in filters) else seasons_in_query(query)
        timings["seasons"] = sorted(seasons) if seasons else []
        t0 = time.time()
        query_vector = self.embed(query)
        timings["embed_ms"] = (time.time() - t0) * 1000
        t0 = time.time()
        dense_ids = self.dense(query_vector, candidates, filters, seasons)
        timings["qdrant_ms"] = (time.time() - t0) * 1000
        timings["dense_ms"] = timings["embed_ms"] + timings["qdrant_ms"]
        t0 = time.time()
        bm25_ids = self.bm25(query, candidates, filters, seasons)
        timings["bm25_ms"] = (time.time() - t0) * 1000

        # Reciprocal Rank Fusion
        scores, found_by = {}, {}
        for name, ids in (("dense", dense_ids), ("bm25", bm25_ids)):
            for rank, doc_id in enumerate(ids):
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (RRF_K + rank + 1)
                found_by.setdefault(doc_id, []).append(name)
        top = sorted(scores, key=scores.get, reverse=True)[:k]
        if not top:
            return [], timings

        rows = self.db.cursor().execute(
            "SELECT doc_id, type, title, url, text, metadata FROM passages WHERE doc_id IN (SELECT unnest(?))",
            [top],
        ).fetchall()
        by_id = {r[0]: r for r in rows}
        results = []
        for doc_id in top:
            d, ptype, title, url, text, meta = by_id[doc_id]
            results.append({
                "doc_id": d, "type": ptype, "title": title, "url": url, "text": text,
                "metadata": json.loads(meta), "score": round(scores[doc_id], 5),
                "found_by": found_by[doc_id],
            })
        return results, timings


def main():
    ap = argparse.ArgumentParser(description="Try the hybrid retriever")
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--type", help="only this passage type, e.g. match / player_season")
    ap.add_argument("--season", type=int)
    ap.add_argument("--player-id", type=int)
    ap.add_argument("--text", action="store_true", help="print full passage text")
    args = ap.parse_args()

    filters = {"type": args.type, "season": args.season,
               "player_ids": [args.player_id] if args.player_id else None}
    filters = {k: v for k, v in filters.items() if v is not None} or None

    retriever = Retriever()
    results, timings = retriever.search(args.query, k=args.k, filters=filters)
    if timings.get("seasons"):
        print(f"season filter: {timings['seasons']}")
    print(f"embed {timings['embed_ms']:.0f} ms, qdrant {timings['qdrant_ms']:.0f} ms, "
          f"bm25 {timings['bm25_ms']:.0f} ms\n")
    for i, r in enumerate(results, 1):
        print(f"[{i}] {r['title']}  ({r['type']}, found by {'+'.join(r['found_by'])})")
        print(f"    {r['url']}")
        if args.text:
            print("    " + r["text"].replace("\n", "\n    "))
        print()


if __name__ == "__main__":
    main()
