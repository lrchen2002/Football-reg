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
import re
import time

import requests

from answer import LLM_MODEL, NUM_CTX, OLLAMA_URL, check_answer, generate
from entities import EntityResolver, describe, norm
from retrieve import Retriever
from sql_qa import SqlEngine

INTENTS = ["player_stats", "top_players", "market_value_ranking", "head_to_head",
           "club_record", "competition_stats", "other_sql", "none"]
METRICS = ["goals", "assists", "goals_and_assists", "appearances", "minutes", "yellow_cards", "red_cards"]
FOLLOWUP_TYPES = ["match", "player_season", "player_profile", "transfers", "club", "any"]
HYBRID_INTENTS = {"top_players", "market_value_ranking", "player_stats"}  # intents that yield players

ROUTER_SCHEMA = {
    "type": "object",
    "properties": {
        "route": {"type": "string", "enum": ["sql", "retrieval", "hybrid"]},
        "intent": {"type": "string", "enum": INTENTS},
        "metric": {"type": "string", "enum": METRICS},
        "limit": {"type": "integer"},
        "sql_part": {"type": "string"},
        "followup": {"type": "string"},
        "followup_type": {"type": "string", "enum": FOLLOWUP_TYPES},
    },
    "required": ["route", "intent", "metric", "limit", "sql_part", "followup", "followup_type"],
}

ROUTER_PROMPT = """You route questions for a football (soccer) Q&A system that has two tools:
- "sql": exact calculations over the whole database: totals, counts, comparisons, rankings, records.
- "retrieval": text search over match reports, player profiles, transfer histories and club profiles,
  for descriptive questions (who scored in one match, where a player was born, a transfer history,
  a club's stadium or coach).
- "hybrid": the question first needs SQL to FIND a player (a top scorer, the most valuable player, ...)
  and then asks for details about that player that only text search has (his matches against a club,
  his transfer history, his profile). Then also fill:
    sql_part: the part answered by SQL, as a short question;
    followup: what to search for about the player(s) found, e.g. "matches against Manchester City";
    followup_type: match, player_season, player_profile, transfers, club or any.
  For "sql" and "retrieval" use sql_part "", followup "" and followup_type "any".

intent (use "none" when route is "retrieval"):
- player_stats: goals/assists/appearances/minutes/cards of specific NAMED player(s): one season, a club,
  a whole career, or comparing named players.
- top_players: ranking players by a statistic (top scorers, most assists/appearances/cards), optionally
  in a competition, season or club.
- market_value_ranking: most valuable players, optionally at a club or in a league.
- head_to_head: record between two named clubs or national teams.
- club_record: one club's results or goals over a season or competition (wins, losses, goals scored).
- competition_stats: totals for a whole competition/league in a season: number of matches, goals,
  yellow cards or red cards.
- other_sql: any other count or aggregation the tables can answer (e.g. biggest attendance, the
  match with most goals, the oldest player).
metric: the statistic asked about (default "goals"); use "goals_and_assists" when goals and assists are
asked about together (goal contributions). limit: number of items for rankings (default 10).

Examples:
"How many goals did Rashford score in 2017/18?" -> sql, player_stats, goals
"Who scored more for Man Utd, Antony or Sancho?" -> sql, player_stats, goals
"How many assists has Bruno Fernandes made for Manchester United?" -> sql, player_stats, assists
"Top 5 scorers in the 2023/24 Premier League" -> sql, top_players, goals, 5
"Who made the most appearances for Arsenal?" -> sql, top_players, appearances
"Most valuable players at Real Madrid" -> sql, market_value_ranking
"Arsenal vs Tottenham head to head" -> sql, head_to_head
"How many games did Liverpool win in the 2019/20 Premier League?" -> sql, club_record
"How many goals did Liverpool concede in the 2019/20 Premier League?" -> sql, club_record
"How many red cards were given in Serie A 2021/22?" -> sql, competition_stats, red_cards
"How many goals were scored in the 2022/23 Premier League?" -> sql, competition_stats, goals
"Which match had the highest attendance in the 2022/23 Premier League?" -> sql, other_sql
"Who scored for Germany against Costa Rica in 2006?" -> retrieval, none
"What is James Milner's transfer history?" -> retrieval, none
"Which stadium does Inter Milan play in?" -> retrieval, none
"Where was Klose born?" -> retrieval, none
"How did the top scorer of the 2023/24 Premier League do against Manchester City?" -> hybrid, top_players,
  goals, limit 1, sql_part "top scorer of the 2023/24 Premier League", followup "matches against
  Manchester City", followup_type match
"Who scored the most goals for Arsenal in 2022/23 and what is his transfer history?" -> hybrid,
  top_players, goals, limit 1, sql_part "most goals for Arsenal in 2022/23", followup "transfer history",
  followup_type transfers
"Who is the most valuable player at Real Madrid and where was he born?" -> hybrid, market_value_ranking,
  limit 1, sql_part "most valuable player at Real Madrid", followup "player profile, place of birth",
  followup_type player_profile"""


# questions that need ORDER BY over matches: search cannot tell which match is "first"
EVENT_SUPERLATIVE = re.compile(
    r"\b(opening|first|last|latest|most\s+recent|earliest)\s+(match|game|fixture)\b"
    r"|\b(biggest|largest|heaviest|widest)\s+(win|victory|defeat|loss|margin)\b"
    r"|\bhighest[-\s]scoring\s+(match|game)\b", re.I)

# words about a team's results: with a club and no player, the question is a club record
CLUB_RECORD_WORDS = re.compile(
    r"\b(concede[sd]?|conceding|goals\s+against|clean\s+sheets?|wins?|won|lose|loses|lost|loss(es)?|"
    r"draws?|drew|record|points|unbeaten)\b", re.I)

FOLLOW_UP = re.compile(r"\b(his|her|him|he|she|they|their|them|that|those|it|its|same)\b|^\s*(what|how)\s+about\b|^\s*and\b", re.I)

NON_LATIN = re.compile(r"[\u0400-\u04FF\u0600-\u06FF\u3040-\u30FF\u3400-\u9FFF\uAC00-\uD7AF]")

TRANSLATE_PROMPT = """Translate the user's football (soccer) question into English.
Write player, club and competition names in their usual English / Latin spelling as used on
Transfermarkt (e.g. 万比萨卡 -> Aaron Wan-Bissaka, 曼联 -> Manchester United, 英超 -> Premier League).
Keep numbers, years and seasons exactly as written (19/20 stays 19/20).
Return JSON: {"english": "<translation>"}"""


def merge_entities(a, b):
    """Union of two entity results (translated question + original question)."""
    merged = {k: list(a[k]) for k in ("players", "clubs", "competitions")}
    for k in merged:
        ids = {e["id"] for e in merged[k]}
        merged[k] += [e for e in b[k] if e["id"] not in ids]
    merged["seasons"] = a["seasons"] or b["seasons"]
    merged["bare_years"] = a["bare_years"] if a["seasons"] else b["bare_years"]
    return merged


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


METRIC_WORDS = {"goals": "goal", "goals_and_assists": "goal", "assists": "assist", "appearances": "appearance", "minutes": "minute",
                "yellow_cards": "yellow card", "red_cards": "red card"}
VERIFIED_INTENTS = {"player_stats", "head_to_head", "club_record", "competition_stats"}


def key_figures(plan, total_line):
    """The numbers an answer MUST contain, read from a SQL TOTAL line."""
    intent = plan.get("intent")
    if intent == "player_stats":
        word = METRIC_WORDS.get(plan.get("metric"), "goal")
        m = re.search(rf"(\d[\d,]*) {word}s?\b", total_line)
        return [m.group(1).replace(",", "")] if m else []
    if intent == "head_to_head":
        head = total_line.split("Goals:")[0]
        return re.findall(r"\d+", head)
    if intent == "competition_stats":
        word = {"yellow_cards": "yellow card", "red_cards": "red card"}.get(plan.get("metric"), "goal")
        m = re.search(rf"(\d[\d,]*) {word}s?\b", total_line)
        return [m.group(1).replace(",", "")] if m else []
    if intent == "club_record":
        return [m.group(1) for m in re.finditer(r"(\d+) (?:won|drawn|lost)", total_line)]
    return []


def has_number(text, number):
    return re.search(rf"(?<![\d.,]){re.escape(number)}(?!\d)", text.replace(",", "")) is not None


def verified_answer(plan, answer, passages):
    """If the answer misses a key figure of a SQL TOTAL line, rebuild it from the TOTAL lines.

    Returns the new answer, or None when the model's answer already contains every key figure.
    """
    totals = []
    for i, p in enumerate(passages, 1):
        if p.get("type") != "sql_result":
            continue
        line = next((l for l in p["text"].split("\n") if l.startswith("TOTAL")), None)
        if line:
            totals.append((i, p, line))
    if not totals:
        return None
    missing = [f for _, _, line in totals for f in key_figures(plan, line) if not has_number(answer, f)]
    if not missing:
        return None
    parts = []
    for i, p, line in totals:
        if line.startswith("TOTAL for "):
            sentence = line[len("TOTAL for "):]
        else:  # "TOTAL: 25 matches: ..." -> "Arsenal FC vs Tottenham Hotspur - head to head: 25 matches: ..."
            sentence = p["title"] + ": " + line.split(":", 1)[1].strip()
        parts.append(f"{sentence.rstrip('.')} [{i}].")
        notes = [l for l in p["text"].split("\n") if l.startswith(("Note:", "Coverage note:"))]
        parts += [f"{n.rstrip('.')} [{i}]." for n in notes[:1]]
    return " ".join(parts)


class Pipeline:
    def __init__(self):
        self.retriever = Retriever()
        self.resolver = EntityResolver()
        self.sql = SqlEngine(self.resolver)
        self.http = requests.Session()

    def warm_up(self):
        """Load both models into GPU memory now, so the first user question is not slow
        (and the router does not time out while the model loads)."""
        self.http.post(f"{OLLAMA_URL}/api/chat", json={
            "model": LLM_MODEL, "messages": [{"role": "user", "content": "ok"}], "stream": False,
            "keep_alive": "24h", "options": {"num_ctx": NUM_CTX, "num_predict": 1},
        }, timeout=600).raise_for_status()
        self.retriever.embed("warm up")

    def translate(self, question):
        r = self.http.post(f"{OLLAMA_URL}/api/chat", json={
            "model": LLM_MODEL, "stream": False, "keep_alive": "24h",
            "format": {"type": "object", "properties": {"english": {"type": "string"}}, "required": ["english"]},
            "options": {"temperature": 0, "num_ctx": NUM_CTX},
            "messages": [{"role": "system", "content": TRANSLATE_PROMPT},
                         {"role": "user", "content": question}],
        }, timeout=180)
        r.raise_for_status()
        return json.loads(r.json()["message"]["content"])["english"].strip()

    def route(self, question, ents):
        r = self.http.post(f"{OLLAMA_URL}/api/chat", json={
            "model": LLM_MODEL, "stream": False, "keep_alive": "24h", "format": ROUTER_SCHEMA,
            "options": {"temperature": 0, "num_ctx": NUM_CTX},  # same num_ctx as generation: no model reload
            "messages": [
                {"role": "system", "content": ROUTER_PROMPT},
                {"role": "user", "content": f"Question: {question}\nRecognised entities:\n" + "\n".join(describe(ents))},
            ],
        }, timeout=180)  # generous: the first call after a restart also loads the model
        r.raise_for_status()
        plan = json.loads(r.json()["message"]["content"])
        return self.check_plan(plan, ents, question)

    @staticmethod
    def check_plan(plan, ents, question=""):
        """Deterministic sanity checks: an intent without the entities it needs is not runnable.

        Applied to both "sql" and "hybrid" routes.
        """
        plan = dict(plan)
        route, intent = plan.get("route"), plan.get("intent")
        if route not in ("sql", "hybrid") and EVENT_SUPERLATIVE.search(question or ""):
            # "opening match", "biggest win": needs ordering, which only SQL can do
            plan.update(route="sql", intent="other_sql")
            return plan
        if route not in ("sql", "hybrid"):
            plan.update(route="retrieval", intent="none")
            return plan
        if (ents["clubs"] and not ents["players"] and intent in ("player_stats", "top_players", "none", "other_sql")
                and CLUB_RECORD_WORDS.search(question or "") and len(ents["clubs"]) == 1):
            # "How many goals did Liverpool concede in 2019/20?" is about the team, not a player
            intent = "club_record"
            plan["route"] = route = "sql"
        if intent == "player_stats" and not ents["players"]:
            intent = "top_players" if ents["clubs"] or ents["competitions"] else "none"
        if intent == "head_to_head" and len(ents["clubs"]) < 2:
            intent = "none"  # don't silently answer a different question
        if intent == "club_record" and not ents["clubs"]:
            intent = "none"
        if intent == "competition_stats" and not ents["competitions"]:
            intent = "other_sql"
        # an exact date ("on 2014-03-30") asks about one specific match: that is a match report
        if intent in ("head_to_head", "club_record") and re.search(r"\b\d{4}-\d{2}-\d{2}\b", question):
            intent = "none"
        plan["intent"] = intent
        if intent == "none":
            plan["route"] = "retrieval"
        elif route == "hybrid" and (intent not in HYBRID_INTENTS or not plan.get("followup")):
            plan["route"] = "sql"  # nothing to look up afterwards: plain SQL
        return plan

    def follow_up(self, plan, player_ids, sql_ents, k):
        """Second step of a hybrid question: filtered search about the players SQL found."""
        follow_ents = self.resolver.find(plan["followup"])
        filters = {"player_ids": player_ids}
        if plan.get("followup_type") and plan["followup_type"] != "any":
            filters["type"] = plan["followup_type"]
        club_ids = [c["id"] for c in follow_ents["clubs"]]
        if club_ids:
            filters["club_ids"] = club_ids
        seasons = follow_ents["seasons"] or sql_ents["seasons"]
        if seasons and filters.get("type") in ("match", "player_season"):
            filters["season"] = seasons
        names = " ".join(self.resolver.players[p]["name"] for p in player_ids if p in self.resolver.players)
        query = f"{names} {plan['followup']}".strip()

        # "against club X": a match with the player and club X is only "against X" if the player
        # was not playing FOR X. Check that in the database first (e.g. Haaland vs Manchester City).
        notes = []
        if filters.get("type") == "match" and club_ids:
            own = self.clubs_played_for(player_ids, filters.get("season"))
            for cid in [c for c in club_ids if c in own]:
                club_name = self.resolver.clubs[cid]["name"]
                period = (" in the " + ", ".join(f"{x}/{(x + 1) % 100:02d}" for x in filters["season"]) + " season"
                          if filters.get("season") else "")
                for pid in player_ids:
                    if cid in self.clubs_played_for([pid], filters.get("season")):
                        player = self.resolver.players[pid]
                        notes.append({
                            "doc_id": f"note:own_club:{pid}:{cid}", "type": "sql_result",
                            "title": f"Database check: {player['name']} played for {club_name}",
                            "url": player["url"], "metadata": {},
                            "text": (f"Database check: {player['name']} played FOR {club_name}{period}, so there are "
                                     f"no matches of {player['name']} AGAINST {club_name}{period} in the dataset."),
                        })
            filters["club_ids"] = [c for c in club_ids if c not in own]
            if not filters["club_ids"]:
                lines = [f"Follow-up search skipped: the player(s) played for "
                         f"{', '.join(self.resolver.clubs[c]['name'] for c in club_ids)} themselves."]
                return notes, lines

        passages, _ = self.retriever.search(query, k=max(3, k - 2), filters=filters)
        shown = {key: v for key, v in filters.items()}
        lines = [f"Follow-up search: \"{query}\" with filters {shown}"]
        if not passages:
            lines.append("Follow-up search found no matching passages.")
            # say what is missing, so the answer can still give the SQL part
            # ("the top scorer was X; the data has no matches of X against Y")
            if filters.get("type") == "match" and filters.get("club_ids"):
                period = (" in the " + ", ".join(f"{x}/{(x + 1) % 100:02d}" for x in filters["season"]) + " season"
                          if filters.get("season") else "")
                for pid in player_ids:
                    player = self.resolver.players.get(pid)
                    if not player:
                        continue
                    clubs = ", ".join(self.resolver.clubs[c]["name"] for c in filters["club_ids"])
                    notes.append({
                        "doc_id": f"note:no_matches:{pid}", "type": "sql_result",
                        "title": f"Database check: no matches of {player['name']} against {clubs}",
                        "url": player["url"], "metadata": {},
                        "text": (f"Database check: the dataset has no matches in which {player['name']} played "
                                 f"against {clubs}{period}."),
                    })
        return notes + passages, lines

    def add_latest_manager(self, passages):
        """Club profiles can list an outdated coach; match records are newer. Add the manager of
        the club's most recent match to each club profile shown to the model (copies, so the
        cached passages are not changed)."""
        out = []
        for p in passages:
            cid = (p.get("metadata") or {}).get("club_id")
            if p.get("type") == "club" and cid is not None:
                try:
                    rows = self.sql.query(
                        "SELECT date, CASE WHEN home_club_id = ? THEN home_club_manager_name "
                        "ELSE away_club_manager_name END AS manager FROM games "
                        "WHERE (home_club_id = ? OR away_club_id = ?) AND home_club_goals IS NOT NULL "
                        "ORDER BY date DESC LIMIT 1", [cid, cid, cid])
                except Exception:
                    rows = []
                if rows and rows[0]["manager"]:
                    latest, date = rows[0]["manager"], str(rows[0]["date"])[:10]
                    lines = p["text"].split("\n")
                    coach_idx = next((i for i, l in enumerate(lines) if l.startswith("Coach:")), None)
                    profile_coach = lines[coach_idx][len("Coach:"):].strip().rstrip(".") if coach_idx is not None else None
                    if profile_coach and profile_coach != latest:
                        # put the newer information first, where a small model will read it
                        lines[coach_idx] = (f"Manager in the most recent match ({date}): {latest}. "
                                            f"The club profile still lists {profile_coach} as coach, "
                                            f"which may be outdated.")
                    elif coach_idx is not None:
                        lines[coach_idx] = f"Coach: {latest} (also the manager in the most recent match, {date})."
                    else:
                        lines.insert(1, f"Manager in the most recent match ({date}): {latest}.")
                    p = dict(p, text="\n".join(lines))
            out.append(p)
        return out

    def clubs_played_for(self, player_ids, seasons=None):
        sql = ("SELECT DISTINCT a.player_club_id FROM appearances a JOIN games g ON g.game_id = a.game_id "
               f"WHERE a.player_id IN ({', '.join('?' * len(player_ids))})")
        args = list(player_ids)
        if seasons:
            sql += f" AND g.season IN ({', '.join('?' * len(seasons))})"
            args += list(seasons)
        return {r["player_club_id"] for r in self.sql.query(sql, args)}

    def is_follow_up(self, question):
        """A question with a pronoun ("his assists") and no name of its own refers to the previous one."""
        if not FOLLOW_UP.search(question):
            return False
        ents = self.resolver.find(question)
        if ents["players"]:
            return False
        # "What about ...", "How about ...", "And ..." always continue the previous question
        if re.match(r"\s*((what|how)\s+about|and)\b", question, re.I):
            return True
        # otherwise only a question with no subject of its own ("What were his assists?") is a
        # follow-up; one naming a club, competition or season stands on its own
        # ("Who scored the most for Arsenal in 2022/23 and what is his transfer history?")
        return not (ents["clubs"] or ents["competitions"] or ents["seasons"])

    def ask(self, question, k=6, on_token=None, previous_question=None):
        timings = {}
        t_start = time.time()
        follow_up_of = None
        if previous_question and self.is_follow_up(question):
            # "What about his assists?" -> answer it together with the question it follows
            follow_up_of = previous_question
            question = f"{previous_question} {question}"

        # Non-English questions: translate for entity resolution, routing and search;
        # the original question is still used for the answer (same language as asked).
        search_question, translation = question, None
        if NON_LATIN.search(question):
            t0 = time.time()
            try:
                translation = self.translate(question)
                search_question = translation
            except Exception:
                translation = None
            timings["translate_ms"] = (time.time() - t0) * 1000

        t0 = time.time()
        ents = self.resolver.find(search_question)
        if translation:
            ents = merge_entities(ents, self.resolver.find(question))  # keeps the CJK name table as backup
        timings["entities_ms"] = (time.time() - t0) * 1000

        t0 = time.time()
        try:
            plan = self.route(search_question, ents)
        except Exception as e:
            plan = {"route": "retrieval", "intent": "none", "error": f"router failed: {e}"}
        timings["router_ms"] = (time.time() - t0) * 1000

        passages, sql, route, note = None, None, "retrieval", None
        extra_lines = []
        premise_checks = []
        if plan["route"] in ("sql", "hybrid"):
            t0 = time.time()
            sql_question, sql_ents = search_question, ents
            if plan["route"] == "hybrid" and plan.get("sql_part"):
                # resolve entities of the SQL part alone, so the follow-up's club
                # ("against Manchester City") does not filter the ranking
                sql_question = plan["sql_part"]
                part = self.resolver.find(sql_question)
                if part["players"] or part["clubs"] or part["competitions"] or part["seasons"]:
                    sql_ents = part
            try:
                res = self.sql.run(plan["intent"], sql_question, sql_ents, plan)
                if res and res["passages"]:
                    passages, sql, route = res["passages"], res["sql"], "sql"
            except Exception as e:
                note = f"SQL path failed, answered with text search instead ({e})"
            timings["sql_ms"] = (time.time() - t0) * 1000

            if plan["route"] == "hybrid" and passages and res.get("player_ids"):
                t0 = time.time()
                passages = passages[:5]
                follow, lines = self.follow_up(plan, res["player_ids"][:2], sql_ents, k)
                passages += [p for p in follow if p["doc_id"] not in {x["doc_id"] for x in passages}]
                premise_checks = [p for p in passages if p["doc_id"].startswith("note:")]
                extra_lines = lines
                route = "hybrid"
                timings["followup_ms"] = (time.time() - t0) * 1000

        if passages is None:
            filters = None
            passages, rt = self.retriever.search(search_question, k=k, filters=filters)
            timings.update(rt)

        passages = self.add_latest_manager(passages)
        timings["retrieval_ms"] = (time.time() - t_start) * 1000  # everything before generation
        notes = name_notes(ents)
        if premise_checks:
            refs = ", ".join(f"[{passages.index(p) + 1}]" for p in premise_checks)
            premise = (f"Important: part of this question rests on a false premise, explained by the "
                       f"Database check source(s) {refs}. Do not refuse: first answer the part the other "
                       f"sources answer, then explain the Database check, with citations.")
            notes = f"{notes}\n{premise}" if notes else premise
        result = generate(question, passages, on_token=on_token, timings=timings, notes=notes)

        if route == "sql" and plan.get("intent") in VERIFIED_INTENTS and not result["checks"]["refused"]:
            # the SQL figures are exact: make sure the answer states them correctly.
            # A refusal is kept: the question may ask for something the SQL result does not
            # cover (xG, a youth team), and replacing it would answer a different question.
            rebuilt = verified_answer(plan, result["answer"], passages)
            if rebuilt:
                result["answer"] = rebuilt
                checks = check_answer(rebuilt, passages, question)
                checks["repaired_citations"] = result["checks"].get("repaired_citations", 0)
                checks["fallback_answer"] = True
                result["checks"] = checks

        if premise_checks and result["checks"]["refused"]:
            # the model still refused: build the answer from the database facts themselves
            parts = []
            for i, p in enumerate(passages, 1):
                if p in premise_checks:
                    parts.append(f"{p['text']} [{i}]")
                elif p["type"] == "sql_result":
                    fact = next((l for l in p["text"].split("\n") if l.startswith(("Rank ", "TOTAL"))), None)
                    if fact:
                        parts.append(f"{fact.rstrip('.')} [{i}].")
            if parts:
                result["answer"] = " ".join(parts)
                checks = check_answer(result["answer"], passages, question)
                checks["repaired_citations"] = result["checks"].get("repaired_citations", 0)
                checks["fallback_answer"] = True
                result["checks"] = checks
        entity_lines = describe(ents) + extra_lines
        if follow_up_of:
            entity_lines = [f"Follow-up: read together with the previous question \"{follow_up_of}\""] + entity_lines
        if translation:
            entity_lines = [f"Translated question: {translation}"] + entity_lines
        result.update({"route": route, "plan": plan, "sql": sql, "note": note,
                       "entities": entity_lines,
                       "resolved_question": question})  # a follow-up includes the question it follows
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
    if result["checks"].get("fallback_answer"):
        print("(answer rebuilt from the database figures:)\n" + result["answer"] + "\n")
    elif result["checks"].get("repaired_citations"):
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
    print(f"Timings: translate {t.get('translate_ms', 0):.0f} ms, entities {t.get('entities_ms', 0):.0f} ms, router {t.get('router_ms', 0):.0f} ms, "
          f"sql {t.get('sql_ms', 0):.0f} ms, lookup total {t.get('retrieval_ms', 0):.0f} ms, "
          f"first token {t.get('first_token_ms', 0):.0f} ms, total {(time.time() - t0) * 1000:.0f} ms")


if __name__ == "__main__":
    main()
