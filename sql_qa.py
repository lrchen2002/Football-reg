"""
Text-to-SQL for questions that need exact calculations (totals, comparisons,
rankings), in three layers:

  1. Templates   - common intents (player totals, rankings, head-to-head, ...) run
                   hand-written, parameterised SQL. The LLM only picks the intent;
                   IDs come from entity resolution, so the SQL cannot be wrong.
  2. Free SQL    - anything else: the LLM writes SQL, which is validated before it
                   runs (single SELECT, known tables/columns, real competition IDs,
                   LIMIT added, read-only connection, timeout).
  3. Retry/stop  - on a validation or execution error the error is sent back to the
                   LLM (max 2 retries); after that the caller falls back to retrieval.

Results become "passages" (text + Transfermarkt URL), so the normal generation,
citation repair and checks are reused.
"""
import json
import os
import threading
from collections import defaultdict
from datetime import date, datetime

import requests
import sqlglot
from sqlglot import exp
from sqlglot.optimizer.qualify import qualify

from answer import LLM_MODEL, NUM_CTX, OLLAMA_URL
from build_passages import generic_season, money, plural, player_page
from entities import describe
from retrieve import season_text

QUERY_TIMEOUT_S = 10
MAX_ROWS = 25

COVERAGE_NOTE = (
    "Coverage note: the dataset only includes matches from 2012/13 onwards for European leagues and cups "
    "(from 2024 for most other leagues), plus World Cups and Euros; league cups, youth, reserve and women's "
    "teams are not included, so totals can be lower than a player's real career numbers."
)

METRICS = {
    "goals": "SUM(a.goals)", "assists": "SUM(a.assists)", "appearances": "COUNT(*)",
    "goals_and_assists": "SUM(a.goals) + SUM(a.assists)",
    "minutes": "SUM(a.minutes_played)", "yellow_cards": "SUM(a.yellow_cards)", "red_cards": "SUM(a.red_cards)",
}
STAT_KEYS = ("apps", "goals", "assists", "minutes", "yellows", "reds")


def ph(values):
    return ", ".join("?" for _ in values)


def matches(n):
    return f"{n} match" if n == 1 else f"{n} matches"


def stats_text(d):
    return ", ".join([
        plural(d["apps"], "appearance"), plural(d["goals"], "goal"), plural(d["assists"], "assist"),
        plural(d["minutes"], "minute"), plural(d["yellows"], "yellow card"), plural(d["reds"], "red card"),
    ])


def rates_text(d):
    """Per-appearance figures, computed here so the LLM never has to do arithmetic."""
    apps = d["apps"] or 0
    if not apps:
        return None
    text = (f"Goals plus assists in total: {d['goals'] + d['assists']}. "
            f"Per appearance: {d['goals'] / apps:.2f} goals, {d['assists'] / apps:.2f} assists, "
            f"{(d['goals'] + d['assists']) / apps:.2f} goals plus assists")
    if d["goals"]:
        text += f"; one goal every {d['minutes'] / d['goals']:.0f} minutes"
    return text + "."


def add_up(rows):
    total = {k: 0 for k in STAT_KEYS}
    for r in rows:
        for k in STAT_KEYS:
            total[k] += r[k] or 0
    return total


def grouped(rows, key):
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    return {k: add_up(v) for k, v in groups.items()}


def make_passage(i, intent, title, url, lines):
    text = "\n".join([title] + [line for line in lines if line])
    return {"doc_id": f"sql:{intent}:{i}", "type": "sql_result", "title": title,
            "url": url, "text": text, "metadata": {}}


def inline_sql(sql, args):
    """SQL with parameters filled in, for display only."""
    for a in args or []:
        sql = sql.replace("?", f"'{a}'" if isinstance(a, str) else str(a), 1)
    return sql.strip()


def fmt(v):
    if isinstance(v, (date, datetime)):
        return str(v)[:10]
    if isinstance(v, float):
        return f"{v:.2f}".rstrip("0").rstrip(".")
    return str(v)


SQL_SYSTEM = """You write ONE DuckDB SQL query for a football (soccer) database built from Transfermarkt.

Rules:
- Return JSON: {"sql": "<query>"} containing a single SELECT statement, no comments.
- Use only the tables and columns listed below.
- games.season is the season START year: the 2023/24 season is season = 2023.
- appearances has one row per player per match (goals, assists, minutes_played, yellow_cards,
  red_cards); join games ON games.game_id = appearances.game_id to filter by season.
- club_games has one row per club per match (own_goals, opponent_goals, is_win, hosting).
- Filter players by player_id, clubs by club_id and competitions by competition_id, using the IDs
  from "Known entities". Never filter by a name when an ID is given.
- Include the url column of the main entity when possible (players.url, clubs.url or games.url).
- Rankings need ORDER BY; always LIMIT 25 or less.
- "First/opening/last match" of a competition or season: pick the ONE match in a subquery, e.g.
  WHERE games.game_id = (SELECT game_id FROM games WHERE <filters> ORDER BY date ASC LIMIT 1)
  (DESC for last), and select date, home_club_name, away_club_name, home_club_goals, away_club_goals, url.
  To also list the goalscorers, LEFT JOIN game_events ON game_events.game_id = games.game_id AND
  game_events.type = 'Goals', LEFT JOIN players ON players.player_id = game_events.player_id, select
  game_events.minute and players.name, and ORDER BY game_events.minute. Do NOT put LIMIT 1 on this outer
  query: it would keep only one goal.
- "Biggest win": ORDER BY ABS(home_club_goals - away_club_goals) DESC.

Tables (column type):
{schema}"""


class SqlEngine:
    def __init__(self, resolver):
        self.r = resolver
        self.con = resolver.con  # read-only connection; every query uses its own cursor
        cur = self.con.cursor()
        self.latest_season = cur.execute("SELECT max(season) FROM games").fetchone()[0]
        self.schema = {}
        for table, column, dtype in cur.execute("""
            SELECT table_name, column_name, data_type FROM information_schema.columns
            WHERE table_schema = 'main' ORDER BY table_name, ordinal_position
        """).fetchall():
            if table != "data_meta":
                self.schema.setdefault(table, {})[column] = dtype
        self.valid_competitions = set(self.r.competitions)
        self.schema_text = "\n".join(
            f"{t}({', '.join(f'{c} {d}' for c, d in cols.items())})" for t, cols in self.schema.items()
        )

    # ------------------------------------------------------------ helpers

    def query(self, sql, args=None):
        cur = self.con.cursor()
        timer = threading.Timer(QUERY_TIMEOUT_S, cur.interrupt)
        timer.start()
        try:
            cur.execute(sql, args or [])
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]
        finally:
            timer.cancel()

    def club_name(self, cid):
        return self.r.clubs.get(cid, {}).get("name") or f"club {cid}"

    def comp_name(self, cid):
        return self.r.competitions.get(cid, {}).get("name") or str(cid)

    def scope(self, club_ids, comp_ids, seasons):
        parts = []
        if club_ids:
            parts.append("for " + " / ".join(self.club_name(c) for c in club_ids))
        parts.append("in " + " / ".join(self.comp_name(c) for c in comp_ids) if comp_ids
                     else "in all competitions in the dataset")
        if seasons:
            text = season_text(seasons)
            if text.startswith(("since", "from")):
                parts.append(text)
            else:
                parts.append(f"in the {text} season" + ("s" if len(seasons) > 1 else ""))
        return " ".join(parts)

    def pick_seasons(self, ents, comp_ids):
        """Resolve a bare year ('2024') to one season id, using the match dates."""
        seasons = list(ents["seasons"])
        if not ents["bare_years"]:
            return seasons, None
        picked = []
        for y in ents["bare_years"]:
            where, args = "season IN (?, ?)", [y - 1, y]
            if comp_ids:
                where += f" AND competition_id IN ({ph(comp_ids)})"
                args += comp_ids
            row = self.query(
                f"SELECT season, count(*) FILTER (WHERE year(date) = ?) AS n FROM games "
                f"WHERE {where} GROUP BY season ORDER BY n DESC LIMIT 1", [y] + args)
            picked.append(row[0]["season"] if row else y - 1)
        picked = sorted(set(picked))
        note = (f"Note: the question gave the year {', '.join(map(str, ents['bare_years']))}, "
                f"interpreted as the {', '.join(generic_season(s) for s in picked)} season.")
        return picked, note

    def filters(self, ents, seasons, club_col="a.player_club_id", comp_col="a.competition_id",
                season_col="g.season"):
        where, args = [], []
        club_ids = [c["id"] for c in ents["clubs"]]
        comp_ids = [c["id"] for c in ents["competitions"]]
        if club_ids and club_col:
            where.append(f"{club_col} IN ({ph(club_ids)})")
            args += club_ids
        if comp_ids and comp_col:
            where.append(f"{comp_col} IN ({ph(comp_ids)})")
            args += comp_ids
        if seasons and season_col:
            where.append(f"{season_col} IN ({ph(seasons)})")
            args += list(seasons)
        return where, args, club_ids, comp_ids

    # ---------------------------------------------------------- templates

    def player_stats(self, ents, plan):
        players = ents["players"]
        if not players:
            return None
        seasons = list(ents["seasons"])
        where, args, club_ids, comp_ids = self.filters(ents, seasons)
        pids = [p["id"] for p in players]
        where.insert(0, f"a.player_id IN ({ph(pids)})")
        args = pids + args
        sql = f"""
SELECT a.player_id, g.season, a.player_club_id AS club_id, a.competition_id,
       COUNT(*) AS apps, SUM(a.goals) AS goals, SUM(a.assists) AS assists,
       SUM(a.minutes_played) AS minutes, SUM(a.yellow_cards) AS yellows, SUM(a.red_cards) AS reds
FROM appearances a JOIN games g ON g.game_id = a.game_id
WHERE {' AND '.join(where)}
GROUP BY a.player_id, g.season, a.player_club_id, a.competition_id
ORDER BY a.player_id, g.season"""
        rows = self.query(sql, args)
        scope = self.scope(club_ids, comp_ids, seasons)

        passages = []
        for i, p in enumerate(players, 1):
            prow = [r for r in rows if r["player_id"] == p["id"]]
            url = player_page(p["url"], "leistungsdaten", seasons[0]) if len(seasons) == 1 else p["url"]
            title = f"{p['name']} {scope} (database query)"
            if not prow:
                lines = [f"Database query result: no appearances found in the dataset for {p['name']} {scope}.",
                         "This may be outside the dataset's coverage.", COVERAGE_NOTE]
            else:
                total = add_up(prow)
                by_season = grouped(prow, "season")
                period = (f"{generic_season(min(by_season))} to {generic_season(max(by_season))}"
                          if len(by_season) > 1 else generic_season(min(by_season)))
                multi = len(by_season) > 1
                covered = "" if seasons else (f" (only the {period} season{'s are' if multi else ' is'} in the "
                                              f"dataset; earlier seasons are not covered)")
                lines = ["Database query result (exact totals over every matching match in the dataset):",
                         f"TOTAL for {p['name']} {scope}{covered}: {stats_text(total)}.",
                         rates_text(total),
                         f"Seasons with appearances in this result: {period}."]
                if len(by_season) > 1:
                    lines.append("By season: " + "; ".join(
                        f"{generic_season(s)}: {plural(d['apps'], 'appearance')}, {plural(d['goals'], 'goal')}, "
                        f"{plural(d['assists'], 'assist')}" for s, d in sorted(by_season.items())) + ".")
                if not club_ids:
                    by_club = grouped(prow, "club_id")
                    if len(by_club) > 1:
                        lines.append("By club: " + "; ".join(
                            f"{self.club_name(c)}: {plural(d['apps'], 'appearance')}, {plural(d['goals'], 'goal')}"
                            for c, d in sorted(by_club.items(), key=lambda x: -x[1]["apps"])) + ".")
                if not comp_ids:
                    by_comp = grouped(prow, "competition_id")
                    if len(by_comp) > 1:
                        lines.append("By competition: " + "; ".join(
                            f"{self.comp_name(c)}: {plural(d['apps'], 'appearance')}, {plural(d['goals'], 'goal')}"
                            for c, d in sorted(by_comp.items(), key=lambda x: -x[1]["apps"])) + ".")
                if ents["bare_years"]:
                    lines.append("Note: the question gave a single year, which can mean two different seasons; "
                                 "both are included above and listed by season.")
                if not seasons:
                    lines.append(COVERAGE_NOTE)
            passages.append(make_passage(i, "player_stats", title, url, lines))
        return {"passages": passages, "sql": inline_sql(sql, args), "player_ids": pids}

    def top_players(self, ents, plan):
        metric = plan.get("metric") if plan.get("metric") in METRICS else "goals"
        limit = max(1, min(int(plan.get("limit") or 10), MAX_ROWS))
        comp_ids = [c["id"] for c in ents["competitions"]]
        seasons, note = self.pick_seasons(ents, comp_ids)
        where, args, club_ids, comp_ids = self.filters(ents, seasons)
        cond = " AND ".join(where) or "TRUE"
        sql = f"""
SELECT a.player_id, any_value(a.player_name) AS name, {METRICS[metric]} AS value,
       COUNT(*) AS apps, SUM(a.goals) AS goals, SUM(a.assists) AS assists,
       list(DISTINCT a.player_club_id) AS clubs
FROM appearances a JOIN games g ON g.game_id = a.game_id
WHERE {cond}
GROUP BY a.player_id
ORDER BY value DESC, apps ASC
LIMIT ?"""
        rows = self.query(sql, args + [limit])
        label = "goals and assists combined" if metric == "goals_and_assists" else metric.replace("_", " ")
        scope = self.scope(club_ids, comp_ids, seasons)
        passages = []
        for rank, r in enumerate(rows, 1):
            info = self.r.players.get(r["player_id"], {})
            name = info.get("name") or r["name"]
            url = info.get("url")
            if url and len(seasons) == 1:
                url = player_page(url, "leistungsdaten", seasons[0])
            clubs = ", ".join(self.club_name(c) for c in (r["clubs"] or []))
            lines = [f"Database query result: ranking of players by {label} {scope} (exact counts).",
                     f"Rank {rank}: {name} ({clubs}) with {r['value']} {label} "
                     f"({plural(r['goals'], 'goal')}, {plural(r['assists'], 'assist')}) in "
                     f"{plural(r['apps'], 'appearance')}.", note]
            if not seasons:
                lines.append(COVERAGE_NOTE)
            passages.append(make_passage(rank, "top_players", f"#{rank} {name} - {label} {scope}", url, lines))
        return {"passages": passages, "sql": inline_sql(sql, args + [limit]),
                "player_ids": [r["player_id"] for r in rows]}

    def market_value_ranking(self, ents, plan):
        limit = max(1, min(int(plan.get("limit") or 10), MAX_ROWS))
        where, args = ["last_season >= ?", "market_value_in_eur IS NOT NULL"], [self.latest_season]
        club_ids = [c["id"] for c in ents["clubs"]]
        comp_ids = [c["id"] for c in ents["competitions"]]
        if club_ids:
            where.append(f"current_club_id IN ({ph(club_ids)})")
            args += club_ids
        if comp_ids:
            where.append(f"current_club_domestic_competition_id IN ({ph(comp_ids)})")
            args += comp_ids
        sql = f"""
SELECT player_id, name, market_value_in_eur, current_club_id, position, url
FROM players
WHERE {' AND '.join(where)}
ORDER BY market_value_in_eur DESC
LIMIT ?"""
        rows = self.query(sql, args + [limit])
        scope = ""
        if club_ids:
            scope += " at " + " / ".join(self.club_name(c) for c in club_ids)
        if comp_ids:
            scope += " in " + " / ".join(self.comp_name(c) for c in comp_ids)
        passages = []
        for rank, r in enumerate(rows, 1):
            lines = [f"Database query result: active players ranked by current market value{scope}.",
                     f"Rank {rank}: {r['name']} ({r['position']}, {self.club_name(r['current_club_id'])}) "
                     f"with a market value of {money(r['market_value_in_eur'])}."]
            passages.append(make_passage(rank, "market_value", f"#{rank} {r['name']} - market value{scope}",
                                         r["url"], lines))
        return {"passages": passages, "sql": inline_sql(sql, args + [limit]),
                "player_ids": [r["player_id"] for r in rows]}

    def head_to_head(self, ents, plan):
        if len(ents["clubs"]) < 2:
            return None
        a, b = ents["clubs"][0], ents["clubs"][1]
        comp_ids = [c["id"] for c in ents["competitions"]]
        seasons, note = self.pick_seasons(ents, comp_ids)
        extra, args = "", [a["id"], b["id"], b["id"], a["id"]]
        if comp_ids:
            extra += f" AND competition_id IN ({ph(comp_ids)})"
            args += comp_ids
        if seasons:
            extra += f" AND season IN ({ph(seasons)})"
            args += seasons
        sql = f"""
SELECT game_id, date, season, competition_id, home_club_id, away_club_id,
       home_club_goals, away_club_goals, url
FROM games
WHERE ((home_club_id = ? AND away_club_id = ?) OR (home_club_id = ? AND away_club_id = ?))
  AND home_club_goals IS NOT NULL{extra}
ORDER BY date DESC"""
        rows = self.query(sql, args)
        scope = (" in " + " / ".join(self.comp_name(c) for c in comp_ids)) if comp_ids else ""
        if seasons:
            scope += " in " + ", ".join(generic_season(s) for s in seasons)
        if not rows:
            lines = [f"Database query result: no matches between {a['name']} and {b['name']}{scope} "
                     f"in the dataset.", COVERAGE_NOTE]
            return {"passages": [make_passage(1, "h2h", f"{a['name']} vs {b['name']}", a.get("url"), lines)],
                    "sql": inline_sql(sql, args)}
        wins_a = wins_b = draws = goals_a = goals_b = 0
        for r in rows:
            ga = r["home_club_goals"] if r["home_club_id"] == a["id"] else r["away_club_goals"]
            gb = r["away_club_goals"] if r["home_club_id"] == a["id"] else r["home_club_goals"]
            goals_a += ga
            goals_b += gb
            wins_a += ga > gb
            wins_b += gb > ga
            draws += ga == gb
        lines = [f"Database query result: all matches between {a['name']} and {b['name']}{scope} in the dataset.",
                 f"TOTAL: {matches(len(rows))}: {a['name']} won {wins_a}, {b['name']} won {wins_b}, "
                 f"{plural(draws, 'draw')}. Goals: {a['name']} {goals_a}, {b['name']} {goals_b}.",
                 f"Period covered: {fmt(rows[-1]['date'])} to {fmt(rows[0]['date'])}.", note]
        if not seasons:
            lines.append(COVERAGE_NOTE)
        passages = [make_passage(1, "h2h", f"{a['name']} vs {b['name']} - head to head", a.get("url"), lines)]
        for i, r in enumerate(rows[:8], 2):
            line = (f"{fmt(r['date'])} ({self.comp_name(r['competition_id'])}, {generic_season(r['season'])}): "
                    f"{self.club_name(r['home_club_id'])} {r['home_club_goals']}-{r['away_club_goals']} "
                    f"{self.club_name(r['away_club_id'])}.")
            passages.append(make_passage(i, "h2h", line, r["url"], [f"Database query result: {line}"]))
        return {"passages": passages, "sql": inline_sql(sql, args)}

    def club_record(self, ents, plan):
        if not ents["clubs"]:
            return None
        club = ents["clubs"][0]
        comp_ids = [c["id"] for c in ents["competitions"]]
        seasons, note = self.pick_seasons(ents, comp_ids)
        extra, args = "", [club["id"]]
        if comp_ids:
            extra += f" AND g.competition_id IN ({ph(comp_ids)})"
            args += comp_ids
        if seasons:
            extra += f" AND g.season IN ({ph(seasons)})"
            args += seasons
        sql = f"""
SELECT g.competition_id, g.season, COUNT(*) AS played,
       SUM(CASE WHEN cg.own_goals > cg.opponent_goals THEN 1 ELSE 0 END) AS won,
       SUM(CASE WHEN cg.own_goals = cg.opponent_goals THEN 1 ELSE 0 END) AS drawn,
       SUM(CASE WHEN cg.own_goals < cg.opponent_goals THEN 1 ELSE 0 END) AS lost,
       SUM(cg.own_goals) AS goals_for, SUM(cg.opponent_goals) AS goals_against
FROM club_games cg JOIN games g ON g.game_id = cg.game_id
WHERE cg.club_id = ? AND cg.own_goals IS NOT NULL{extra}
GROUP BY g.competition_id, g.season
ORDER BY g.season, played DESC"""
        rows = self.query(sql, args)
        scope = self.scope([], comp_ids, seasons)
        if not rows:
            lines = [f"Database query result: no matches found for {club['name']} {scope}.", COVERAGE_NOTE]
            return {"passages": [make_passage(1, "club_record", f"{club['name']} record", club.get("url"), lines)],
                    "sql": inline_sql(sql, args)}
        keys = ("played", "won", "drawn", "lost", "goals_for", "goals_against")
        total = {k: sum(r[k] or 0 for r in rows) for k in keys}

        def record(d):
            return (f"{matches(d['played'])} played, {d['won']} won, {d['drawn']} drawn, {d['lost']} lost, "
                    f"{plural(d['goals_for'], 'goal')} scored, {d['goals_against']} conceded")

        lines = ["Database query result (exact counts over the dataset):",
                 f"TOTAL for {club['name']} {scope}: {record(total)}."]
        if len(rows) > 1:
            lines.append("By competition and season: " + "; ".join(
                f"{self.comp_name(r['competition_id'])} {generic_season(r['season'])}: {record(r)}"
                for r in rows[:20]) + ".")
        lines.append(note)
        if not seasons:
            lines.append(COVERAGE_NOTE)
        return {"passages": [make_passage(1, "club_record", f"{club['name']} {scope} - record",
                                          club.get("url"), lines)],
                "sql": inline_sql(sql, args)}

    def competition_stats(self, ents, plan):
        """Totals for a competition (and seasons): matches, goals, yellow and red cards."""
        comp_ids = [c["id"] for c in ents["competitions"]]
        if not comp_ids:
            return None
        seasons, note = self.pick_seasons(ents, comp_ids)
        where, args = [f"g.competition_id IN ({ph(comp_ids)})"], list(comp_ids)
        if seasons:
            where.append(f"g.season IN ({ph(seasons)})")
            args += seasons
        cond = " AND ".join(where)
        sql = f"""
WITH m AS (
    SELECT g.game_id, g.home_club_goals + g.away_club_goals AS goals
    FROM games g WHERE {cond} AND g.home_club_goals IS NOT NULL),
c AS (
    SELECT SUM(a.yellow_cards) AS yellow_cards, SUM(a.red_cards) AS red_cards
    FROM appearances a JOIN games g ON g.game_id = a.game_id WHERE {cond})
SELECT (SELECT COUNT(*) FROM m) AS matches, (SELECT SUM(goals) FROM m) AS goals,
       c.yellow_cards, c.red_cards
FROM c"""
        r = self.query(sql, args + args)[0]
        scope = " / ".join(self.comp_name(c) for c in comp_ids)
        if seasons:
            scope += " " + season_text(seasons)
        url = self.r.competitions.get(comp_ids[0], {}).get("url")
        if not r["matches"]:
            lines = [f"Database query result: no matches found for {scope} in the dataset.", COVERAGE_NOTE]
        else:
            per = (r["goals"] or 0) / r["matches"]
            lines = ["Database query result (exact counts over the dataset):",
                     f"TOTAL for {scope}: {matches(r['matches'])}, {plural(r['goals'] or 0, 'goal')} "
                     f"({per:.2f} per match), {plural(r['yellow_cards'] or 0, 'yellow card')}, "
                     f"{plural(r['red_cards'] or 0, 'red card')}.",
                     "Cards are counted from player appearance records (a second yellow counts as a red card).",
                     note]
            if not seasons:
                lines.append(COVERAGE_NOTE)
        return {"passages": [make_passage(1, "competition_stats", f"{scope} - totals", url, lines)],
                "sql": inline_sql(sql, args + args)}

    # ------------------------------------------------------- free SQL

    def validate(self, sql):
        """Raise ValueError with a message the LLM can act on; return safe SQL."""
        try:
            statements = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
        except sqlglot.errors.ParseError as e:
            raise ValueError(f"SQL syntax error: {str(e).splitlines()[0]}")
        if len(statements) != 1:
            raise ValueError("Exactly one SQL statement is allowed.")
        tree = statements[0]
        if not isinstance(tree, (exp.Select, exp.Union)):
            raise ValueError("Only SELECT queries are allowed.")
        forbidden = [getattr(exp, n) for n in ("Insert", "Update", "Delete", "Drop", "Create", "Alter",
                                               "AlterTable", "Command", "Pragma") if hasattr(exp, n)]
        if any(tree.find(t) for t in forbidden):
            raise ValueError("Only read-only SELECT queries are allowed.")
        ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
        for t in tree.find_all(exp.Table):
            if t.name.lower() not in ctes and t.name.lower() not in self.schema:
                raise ValueError(f"Unknown table '{t.name}'. Allowed tables: {', '.join(sorted(self.schema))}.")
        try:
            qualify(tree.copy(), schema=self.schema, dialect="duckdb", validate_qualify_columns=True)
        except Exception as e:
            raise ValueError(f"Unknown or ambiguous column: {str(e).splitlines()[0]}")
        for col in tree.find_all(exp.Column):
            if col.name.lower().endswith("competition_id") and col.parent is not None:
                for lit in col.parent.find_all(exp.Literal):
                    if lit.is_string and lit.this not in self.valid_competitions:
                        raise ValueError(f"Unknown competition_id '{lit.this}'. Use the IDs from Known entities.")
        if isinstance(tree, exp.Select) and not tree.args.get("limit"):
            tree = tree.limit(MAX_ROWS)
        return tree.sql(dialect="duckdb")

    def ask_llm_for_sql(self, messages):
        r = requests.post(f"{OLLAMA_URL}/api/chat", json={
            "model": LLM_MODEL, "messages": messages, "stream": False, "keep_alive": "24h",
            "format": {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]},
            "options": {"temperature": 0, "num_ctx": NUM_CTX},
        }, timeout=120)
        r.raise_for_status()
        return json.loads(r.json()["message"]["content"])["sql"]

    def free_sql(self, question, ents, plan, max_attempts=3):
        messages = [
            {"role": "system", "content": SQL_SYSTEM.replace("{schema}", self.schema_text)},
            {"role": "user", "content": f"Question: {question}\n\nKnown entities:\n" + "\n".join(describe(ents))},
        ]
        errors = []
        for _ in range(max_attempts):
            raw = self.ask_llm_for_sql(messages)
            try:
                sql = self.validate(raw)
                rows = self.query(sql)
            except Exception as e:  # validation or execution error -> let the model fix it
                errors.append(str(e))
                messages += [{"role": "assistant", "content": json.dumps({"sql": raw})},
                             {"role": "user", "content": f"That query failed: {e}\nReturn a corrected query."}]
                continue
            if not rows or all(v is None for row in rows for v in row.values()):
                return None  # empty / all-NULL result from generated SQL is not trustworthy -> fall back
            # link to the most specific entity named in the question when rows carry no URL
            fallback_url = next((e.get("url") for kind in ("players", "clubs", "competitions")
                                 for e in ents[kind] if e.get("url")), None)
            scope = "; ".join(describe(ents))
            passages = []
            for i, row in enumerate(rows[:MAX_ROWS], 1):
                url = next((v for k, v in row.items()
                            if "url" in k.lower() and isinstance(v, str) and v.startswith("http")), fallback_url)
                fields = "; ".join(f"{k}: {fmt(v)}" for k, v in row.items() if "url" not in k.lower())
                lines = [f'Database query result for the question "{question}", computed with SQL over the '
                         f"whole dataset (row {i} of {len(rows)}): {fields}.",
                         f"Filters used: {scope}."]
                passages.append(make_passage(i, "free_sql", f"Database query result row {i}", url, lines))
            return {"passages": passages, "sql": sql, "errors": errors}
        raise RuntimeError("Could not produce a valid SQL query: " + " | ".join(errors))

    # ------------------------------------------------------------ entry

    def run(self, intent, question, ents, plan):
        # open ranges ("since 2013/14") end at the latest season in the data
        ents = dict(ents, seasons=[x for x in ents["seasons"] if x <= self.latest_season])
        handlers = {
            "player_stats": self.player_stats, "top_players": self.top_players,
            "market_value_ranking": self.market_value_ranking, "head_to_head": self.head_to_head,
            "club_record": self.club_record, "competition_stats": self.competition_stats,
        }
        if intent in handlers:
            return handlers[intent](ents, plan)
        if intent == "other_sql":
            return self.free_sql(question, ents, plan)
        return None
