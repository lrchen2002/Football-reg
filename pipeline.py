"""
End-to-end question answering:

  question -> entity resolution -> router (LLM, JSON output)
           -> SQL (templates / validated free SQL)   for totals, comparisons, rankings
           -> or hybrid retrieval                    for descriptive questions
           -> grounded generation with citations, repair and checks

If the SQL path cannot answer (missing entities, invalid SQL, no rows from
generated SQL), the question falls back to retrieval.

Quick test:
    python pipeline.py "who scored more goals for man utd, antony or sancho?"
    python pipeline.py "top scorers in the 2023/24 premier league"
"""
import argparse
import json
import time

import requests

from answer import LLM_MODEL, NUM_CTX, OLLAMA_URL, generate
from entities import EntityResolver, describe, norm
from retrieve import Retriever
from sql_qa import SqlEngine

INTENTS = ["player_stats", "top_players", "market_value_ranking", "head_to_head",
           "club_record", "other_sql", "none"]
METRICS = ["goals", "assists", "appearances", "minutes", "yellow_cards", "red_cards"]

ROUTER_SCHEMA = {
    "type": "object",
    "properties": {
        "route": {"type": "string", "enum": ["sql", "retrieval"]},
        "intent": {"type": "string", "enum": INTENTS},
        "metric": {"type": "string", "enum": METRICS},
        "limit": {"type": "integer"},
    },
    "required": ["route", "intent", "metric", "limit"],
}

ROUTER_PROMPT = """You route questions for a football (soccer) Q&A system that has two tools:
- "sql": exact calculations over the whole database: totals, counts, comparisons, rankings, records.
- "retrieval": text search over match reports, player profiles, transfer histories and club profiles,
  for descriptive questions (who scored in one match, where a player was born, a transfer history,
  a club's stadium or coach).

intent (use "none" when route is "retrieval"):
- player_stats: goals/assists/appearances/minutes/cards of specific NAMED player(s): one season, a club,
  a whole career, or comparing named players.
- top_players: ranking players by a statistic (top scorers, most assists/appearances/cards), optionally
  in a competition, season or club.
- market_value_ranking: most valuable players, optionally at a club or in a league.
- head_to_head: record between two named clubs or national teams.
- club_record: one club's results or goals over a season or competition (wins, losses, goals scored).
- other_sql: any other count or aggregation the tables can answer (e.g. red cards in a league season,
  biggest attendance, number of matches).
metric: the statistic asked about (default "goals"). limit: number of items for rankings (default 10).

Examples:
"How many goals did Rashford score in 2017/18?" -> sql, player_stats, goals
"Who scored more for Man Utd, Antony or Sancho?" -> sql, player_stats, goals
"How many assists has Bruno Fernandes made for Manchester United?" -> sql, player_stats, assists
"Top 5 scorers in the 2023/24 Premier League" -> sql, top_players, goals, 5
"Who made the most appearances for Arsenal?" -> sql, top_players, appearances
"Most valuable players at Real Madrid" -> sql, market_value_ranking
"Arsenal vs Tottenham head to head" -> sql, head_to_head
"How many games did Liverpool win in the 2019/20 Premier League?" -> sql, club_record
"How many red cards were given in Serie A 2021/22?" -> sql, other_sql, red_cards
"Who scored for Germany against Costa Rica in 2006?" -> retrieval, none
"What is James Milner's transfer history?" -> retrieval, none
"Which stadium does Inter Milan play in?" -> retrieval, none
"Where was Klose born?" -> retrieval, none"""


def name_notes(ents):
    """Tell the LLM how names in the question were resolved ('awb' = Aaron Wan-Bissaka)."""
    pairs = []
    for kind, label in (("players", "player"), ("clubs", "club"), ("competitions", "competition")):
        for e in ents[kind]:
            if norm(e["matched"]) != norm(e["name"]):
                pairs.append(f'"{e["matched"]}" = {e["name"]} ({label})')
    if not pairs:
        return None
    return "Names in the question refer to: " + "; ".join(pairs) + "."


class Pipeline:
    def __init__(self):
        self.retriever = Retriever()
        self.resolver = EntityResolver()
        self.sql = SqlEngine(self.resolver)
        self.http = requests.Session()

    def route(self, question, ents):
        r = self.http.post(f"{OLLAMA_URL}/api/chat", json={
            "model": LLM_MODEL, "stream": False, "keep_alive": "30m", "format": ROUTER_SCHEMA,
            "options": {"temperature": 0, "num_ctx": NUM_CTX},  # same num_ctx as generation: no model reload
            "messages": [
                {"role": "system", "content": ROUTER_PROMPT},
                {"role": "user", "content": f"Question: {question}\nRecognised entities:\n" + "\n".join(describe(ents))},
            ],
        }, timeout=60)
        r.raise_for_status()
        plan = json.loads(r.json()["message"]["content"])
        return self.check_plan(plan, ents)

    @staticmethod
    def check_plan(plan, ents):
        """Deterministic sanity checks: an intent without the entities it needs is not runnable."""
        plan = dict(plan)
        intent = plan.get("intent")
        if plan.get("route") != "sql":
            plan.update(route="retrieval", intent="none")
            return plan
        if intent == "player_stats" and not ents["players"]:
            plan["intent"] = "top_players" if ents["clubs"] or ents["competitions"] else "none"
        if intent == "head_to_head" and len(ents["clubs"]) < 2:
            plan["intent"] = "none"  # don't silently answer a different question
        if intent == "club_record" and not ents["clubs"]:
            plan["intent"] = "none"
        if plan["intent"] == "none":
            plan["route"] = "retrieval"
        return plan

    def ask(self, question, k=6, on_token=None):
        timings = {}
        t_start = time.time()

        t0 = time.time()
        ents = self.resolver.find(question)
        timings["entities_ms"] = (time.time() - t0) * 1000

        t0 = time.time()
        try:
            plan = self.route(question, ents)
        except Exception as e:
            plan = {"route": "retrieval", "intent": "none", "error": f"router failed: {e}"}
        timings["router_ms"] = (time.time() - t0) * 1000

        passages, sql, route, note = None, None, "retrieval", None
        if plan["route"] == "sql":
            t0 = time.time()
            try:
                res = self.sql.run(plan["intent"], question, ents, plan)
                if res and res["passages"]:
                    passages, sql, route = res["passages"], res["sql"], "sql"
            except Exception as e:
                note = f"SQL path failed, answered with text search instead ({e})"
            timings["sql_ms"] = (time.time() - t0) * 1000

        if passages is None:
            filters = None
            passages, rt = self.retriever.search(question, k=k, filters=filters)
            timings.update(rt)

        timings["retrieval_ms"] = (time.time() - t_start) * 1000  # everything before generation
        result = generate(question, passages, on_token=on_token, timings=timings, notes=name_notes(ents))
        result.update({"route": route, "plan": plan, "sql": sql, "note": note,
                       "entities": describe(ents)})
        return result


def main():
    ap = argparse.ArgumentParser(description="Ask a question through the full pipeline")
    ap.add_argument("question")
    ap.add_argument("-k", type=int, default=6)
    args = ap.parse_args()

    pipe = Pipeline()
    t0 = time.time()
    print("\nAnswer:\n")
    result = pipe.ask(args.question, k=args.k, on_token=lambda t: print(t, end="", flush=True))
    print("\n")
    if result["checks"].get("repaired_citations"):
        print("(citations corrected; final answer:)\n" + result["answer"] + "\n")
    print("Entities:")
    for line in result["entities"]:
        print("  " + line)
    print(f"Route: {result['route']}  plan: {result['plan']}")
    if result["note"]:
        print(f"Note: {result['note']}")
    if result["sql"]:
        print("SQL:\n" + result["sql"])
    print("\nSources:")
    for i, p in enumerate(result["passages"], 1):
        mark = "*" if i in result["checks"]["cited"] else " "
        print(f" {mark}[{i}] {p['title']}\n      {p['url']}")
    print("\nChecks:", {k: v for k, v in result["checks"].items() if k != "cited"})
    t = result["timings"]
    print(f"Timings: entities {t.get('entities_ms', 0):.0f} ms, router {t.get('router_ms', 0):.0f} ms, "
          f"sql {t.get('sql_ms', 0):.0f} ms, lookup total {t.get('retrieval_ms', 0):.0f} ms, "
          f"first token {t.get('first_token_ms', 0):.0f} ms, total {(time.time() - t0) * 1000:.0f} ms")


if __name__ == "__main__":
    main()
