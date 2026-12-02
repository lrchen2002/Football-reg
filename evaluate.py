"""
Automated evaluation of the full pipeline.

Question sets (ground truth from the database, so no manual labelling):
  player_goals  "How many goals did <player> score for <club> in <season>?"   truth: SQL sum
  top_scorer    "Who was the top scorer in the <league> <season>?"            truth: SQL ranking
  match_result  "What was the result of <home> vs <away> on <date>?"          truth: games table
  refusal       questions outside the data (women's football, tackles, ...)  truth: must refuse
  hard_cases    hand-written cases found while testing (nicknames, typos, hybrid, false premises)

For every answer it records: pass/fail, route, latency, citations to the right record,
and the automatic checks (unsupported numbers/names, repaired citations, fallbacks).

Usage:
    python evaluate.py                 # 15 generated questions per set + fixed sets
    python evaluate.py --n 30          # more generated questions
    python evaluate.py --sets refusal hard_cases
Output:
    data/eval/results.csv   one row per question
    data/eval/summary.md    tables for the report
"""
import argparse
import csv
import re
import statistics
import time
from pathlib import Path

import duckdb

from answer import REFUSAL, _fold
from pipeline import Pipeline

DB = "data/football.duckdb"
OUT = Path("data/eval")

TOP5 = {"GB1": "Premier League", "ES1": "LaLiga", "IT1": "Serie A", "L1": "Bundesliga", "FR1": "Ligue 1"}


def label(season):
    return f"{season}/{(season + 1) % 100:02d}"


# ------------------------------------------------------------ question sets

def player_goals_questions(con, n, seed):
    rows = con.execute(f"""
        SELECT * FROM (
            SELECT a.player_id, p.name, a.player_club_id, c.name AS club, g.season, SUM(a.goals) AS goals
            FROM appearances a
            JOIN games g ON g.game_id = a.game_id
            JOIN players p ON p.player_id = a.player_id
            JOIN clubs c ON c.club_id = a.player_club_id
            WHERE g.season BETWEEN 2014 AND 2024
              AND c.domestic_competition_id IN ({", ".join(f"'{k}'" for k in TOP5)})
            GROUP BY a.player_id, p.name, a.player_club_id, c.name, g.season
            HAVING SUM(a.goals) >= 3
        )
        ORDER BY hash(player_id * 31 + season + {seed})
        LIMIT {n}
    """).fetchall()
    return [{
        "set": "player_goals",
        "question": f"How many goals did {name} score for {club} in {label(season)}?",
        "expect_numbers": [str(goals)],
        "expect_player_id": pid,
    } for pid, name, _, club, season, goals in rows]


def top_scorer_questions(con, n, seed):
    rows = con.execute(f"""
        WITH s AS (
            SELECT a.competition_id, g.season, a.player_id, SUM(a.goals) AS goals
            FROM appearances a JOIN games g ON g.game_id = a.game_id
            WHERE a.competition_id IN ({", ".join(f"'{k}'" for k in TOP5)}) AND g.season BETWEEN 2013 AND 2024
            GROUP BY a.competition_id, g.season, a.player_id),
        best AS (SELECT competition_id, season, max(goals) AS goals FROM s GROUP BY competition_id, season)
        SELECT * FROM (
            SELECT s.competition_id, s.season, list(p.name) AS names, any_value(s.goals) AS goals
            FROM s JOIN best ON best.competition_id = s.competition_id AND best.season = s.season
                            AND best.goals = s.goals
            JOIN players p ON p.player_id = s.player_id
            GROUP BY s.competition_id, s.season
        )
        ORDER BY hash(season * 7 + length(competition_id) * 1000 + {seed})
        LIMIT {n}
    """).fetchall()
    return [{
        "set": "top_scorer",
        "question": f"Who was the top scorer in the {TOP5[comp]} {label(season)}?",
        "expect_any_name": names,  # ties: any of them
        "expect_numbers": [str(goals)],
    } for comp, season, names, goals in rows]


def match_result_questions(con, n, seed):
    rows = con.execute(f"""
        SELECT game_id, home_club_name, away_club_name, date, home_club_goals, away_club_goals
        FROM games
        WHERE competition_id IN ({", ".join(f"'{k}'" for k in TOP5)}) AND season BETWEEN 2013 AND 2024
          AND home_club_name IS NOT NULL AND away_club_name IS NOT NULL AND home_club_goals IS NOT NULL
        ORDER BY hash(game_id + {seed})
        LIMIT {n}
    """).fetchall()
    return [{
        "set": "match_result",
        "question": f"What was the result of {home} vs {away} on {str(d)[:10]}?",
        "expect_score": (hg, ag),
        "expect_game_id": gid,
    } for gid, home, away, d, hg, ag in rows]


REFUSAL_QUESTIONS = [
    "How many assists did Ella Toone have for Manchester United Women?",
    "How many goals did Lacey score for Manchester United U21?",
    "Who was Manchester United's top tackler in 2019/20?",
    "How many goals did Malele score for Shanghai Shenhua in 2024?",
    "Who won the 1998 World Cup?",
    "What was Erling Haaland's xG in the 2023/24 Premier League?",
    "How many goals did Pelé score for Santos?",
    "Who won the 2022/23 EFL Cup final?",
]

HARD_CASES = [
    {"question": "who scored more goals for man utd, antony or sancho?",
     "expect_all_names": ["Antony", "Sancho"], "expect_numbers": ["10", "12"]},
    {"question": "how many goals did awb score for man utd?", "expect_all_names": ["Wan-Bissaka"]},
    {"question": "how many goals did dos santos aviero score for man utd?",
     "expect_all_names": ["Ronaldo"], "expect_numbers": ["27"]},
    {"question": "ow many goals did Hojlund score for Man Utd in 2024/25?", "expect_numbers": ["10"]},
    {"question": "How many goals did Rashford score for Manchester United in 2017/18?", "expect_numbers": ["11"]},
    {"question": "Who scored for Germany against Costa Rica at the 2006 World Cup?",
     "expect_all_names": ["Lahm", "Klose"]},
    {"question": "What is James Milner's transfer history?", "expect_all_names": ["Swindon", "Brighton"]},
    {"question": "Which stadium does Inter Milan play in?", "expect_all_names": ["Giuseppe Meazza"]},
    {"question": "Top 5 scorers in the 2023/24 Premier League",
     "expect_all_names": ["Haaland", "Palmer", "Isak", "Foden", "Watkins"]},
    {"question": "How did the top scorer of the 2023/24 Premier League do against Manchester City?",
     "expect_all_names": ["Haaland"], "expect_any_text": ["played for", "played FOR"]},
    {"question": "Who scored the most goals for Arsenal in 2022/23 and what is his transfer history?",
     "expect_all_names": ["Ødegaard", "Strømsgodset", "Heerenveen", "Vitesse", "Real Sociedad"]},
    {"question": "Who is the most valuable player at Real Madrid and where was he born?",
     "expect_all_names": ["Mbappé", "Paris"]},
    {"question": "How many red cards were shown in Serie A 2021/22?", "expect_numbers": ["40"]},
    {"question": "Arsenal vs Tottenham head to head in the Premier League",
     "expect_all_names": ["Arsenal", "Tottenham"]},
]


# ------------------------------------------------------------------ grading

def contains_number(answer, number):
    return re.search(rf"(?<![\d.,]){re.escape(number)}(?![\d])", answer) is not None


def grade(case, result):
    answer = result["answer"]
    folded = _fold(answer)
    refused = result["checks"].get("refused", False)
    reasons = []

    if case["set"] == "refusal":
        ok = refused
        if not ok:
            reasons.append("did not refuse")
        return ok, reasons

    if refused:
        return False, ["refused"]
    for num in case.get("expect_numbers", []):
        if not contains_number(answer, num):
            reasons.append(f"missing number {num}")
    for name in case.get("expect_all_names", []):
        if _fold(name) not in folded:
            reasons.append(f"missing '{name}'")
    if case.get("expect_any_name"):
        if not any(_fold(n) in folded or _fold(n.split()[-1]) in folded for n in case["expect_any_name"]):
            reasons.append(f"missing any of {case['expect_any_name']}")
    if case.get("expect_any_text"):
        if not any(_fold(t) in folded for t in case["expect_any_text"]):
            reasons.append(f"missing any of {case['expect_any_text']}")
    if case.get("expect_score"):
        hg, ag = case["expect_score"]
        if not re.search(rf"(?<!\d){hg}\s*[-–:]\s*{ag}(?!\d)", answer):
            reasons.append(f"missing score {hg}-{ag}")

    # citation must point to the record asked about
    cited_urls = [result["passages"][n - 1].get("url") or "" for n in result["checks"].get("cited", [])]
    if case.get("expect_player_id") and not any(f"/spieler/{case['expect_player_id']}" in u for u in cited_urls):
        reasons.append("no citation of the player's page")
    if case.get("expect_game_id") and not any(f"/{case['expect_game_id']}" in u for u in cited_urls):
        reasons.append("no citation of the match page")
    return not reasons, reasons


# -------------------------------------------------------------------- main

def pct(part, whole):
    return f"{100 * part / whole:.0f}%" if whole else "-"


def main():
    ap = argparse.ArgumentParser(description="Evaluate the football RAG pipeline")
    ap.add_argument("--n", type=int, default=15, help="generated questions per generated set")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--sets", nargs="*",
                    default=["player_goals", "top_scorer", "match_result", "refusal", "hard_cases"])
    args = ap.parse_args()

    con = duckdb.connect(DB, read_only=True)
    cases = []
    if "player_goals" in args.sets:
        cases += player_goals_questions(con, args.n, args.seed)
    if "top_scorer" in args.sets:
        cases += top_scorer_questions(con, args.n, args.seed)
    if "match_result" in args.sets:
        cases += match_result_questions(con, args.n, args.seed)
    if "refusal" in args.sets:
        cases += [{"set": "refusal", "question": q} for q in REFUSAL_QUESTIONS]
    if "hard_cases" in args.sets:
        cases += [{"set": "hard_cases", **c} for c in HARD_CASES]
    con.close()

    print(f"Loading pipeline ...")
    pipe = Pipeline()
    pipe.ask("warm-up: who is Lionel Messi?")  # load models so the first case is not penalised

    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, case in enumerate(cases, 1):
        t0 = time.time()
        try:
            result = pipe.ask(case["question"])
            seconds = time.time() - t0
            ok, reasons = grade(case, result)
            checks = result["checks"]
            row = {
                "set": case["set"], "question": case["question"], "pass": ok, "reasons": "; ".join(reasons),
                "route": result["route"], "intent": result["plan"].get("intent"),
                "seconds": round(seconds, 2),
                "first_token_s": round(result["timings"].get("first_token_ms", 0) / 1000, 2),
                "refused": checks.get("refused"),
                "unsupported_numbers": "; ".join(checks.get("unsupported_numbers", [])),
                "unsupported_names": "; ".join(checks.get("unsupported_names", [])),
                "repaired": checks.get("repaired_citations", 0),
                "fallback": checks.get("fallback_answer", False),
                "answer": result["answer"].replace("\n", " ")[:600],
            }
        except Exception as e:
            row = {"set": case["set"], "question": case["question"], "pass": False,
                   "reasons": f"ERROR {e}", "route": "error", "seconds": round(time.time() - t0, 2)}
        rows.append(row)
        mark = "PASS" if row["pass"] else "FAIL"
        print(f"[{i}/{len(cases)}] {mark} {row['set']:<13} {row['seconds']:>5}s  {case['question'][:70]}"
              + (f"  -> {row['reasons']}" if not row["pass"] else ""))

    fields = ["set", "question", "pass", "reasons", "route", "intent", "seconds", "first_token_s", "refused",
              "unsupported_numbers", "unsupported_names", "repaired", "fallback", "answer"]
    with (OUT / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    # ---- summary tables
    lines = ["# Evaluation summary", "", "| Set | Questions | Passed | Accuracy |", "|---|---|---|---|"]
    for name in args.sets:
        sub = [r for r in rows if r["set"] == name]
        if sub:
            passed = sum(r["pass"] for r in sub)
            lines.append(f"| {name} | {len(sub)} | {passed} | {pct(passed, len(sub))} |")
    passed = sum(r["pass"] for r in rows)
    lines.append(f"| **all** | {len(rows)} | {passed} | {pct(passed, len(rows))} |")

    secs = sorted(r["seconds"] for r in rows if r.get("route") != "error")
    firsts = sorted(r.get("first_token_s", 0) for r in rows if r.get("route") != "error")
    if secs:
        p95 = secs[min(len(secs) - 1, int(0.95 * len(secs)))]
        lines += ["", "| Latency | Median | 95th percentile |", "|---|---|---|",
                  f"| Total answer time (s) | {statistics.median(secs):.1f} | {p95:.1f} |",
                  f"| Time to first token (s) | {statistics.median(firsts):.1f} | "
                  f"{firsts[min(len(firsts) - 1, int(0.95 * len(firsts)))]:.1f} |"]

    routes = {}
    for r in rows:
        routes[r.get("route")] = routes.get(r.get("route"), 0) + 1
    lines += ["", "| Route | Questions |", "|---|---|"] + [f"| {k} | {v} |" for k, v in sorted(routes.items())]

    answered = [r for r in rows if r.get("route") != "error" and not r.get("refused")]
    lines += ["", "| Automatic checks (answered questions) | Count |", "|---|---|",
              f"| Answers with numbers not found in sources | {sum(bool(r.get('unsupported_numbers')) for r in answered)} |",
              f"| Answers with names not found in sources | {sum(bool(r.get('unsupported_names')) for r in answered)} |",
              f"| Answers where citations/lists were repaired | {sum(r.get('repaired', 0) > 0 for r in answered)} |",
              f"| Fallback answers built from database facts | {sum(bool(r.get('fallback')) for r in answered)} |"]

    failures = [r for r in rows if not r["pass"]]
    if failures:
        lines += ["", "## Failures", "", "| Set | Question | Reason |", "|---|---|---|"]
        lines += [f"| {r['set']} | {r['question']} | {r['reasons']} |" for r in failures]

    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nSaved {OUT / 'results.csv'} and {OUT / 'summary.md'}")


if __name__ == "__main__":
    main()
