"""
Turn the relational Transfermarkt data in DuckDB into citable text passages.

Five passage types, each linked to the most specific Transfermarkt page:
  match           one per game            -> game page
  player_season   one per player x season -> player's season stats page
  player_profile  one per player          -> player's profile page
  transfers       one per player          -> player's transfer history page
  club            one per club            -> club page

Every passage keeps the row identifiers (game_id, player_id, club_id,
competition_id, season) in its metadata, so citations map to an exact record
and retrieval can later be filtered by ID (needed for hybrid SQL + retrieval).

Usage:
    python build_passages.py                 # all passages
    python build_passages.py --limit 50      # quick test: 50 per type
Output:
    data/passages.parquet       all passages
    data/passages_preview.md    a few examples of each type, for manual checking
"""
import argparse
import json
import math
import os
import time
from collections import defaultdict
from itertools import groupby, islice
from pathlib import Path

import duckdb
import pandas as pd

# ---------------------------------------------------------------- helpers

UPPER_TOKENS = {"uefa", "fa", "dfb", "knvb", "afc", "mx", "hnl", "j1", "pko", "bp", "mls"}


COMPETITION_NAMES = {
    "world-cup": "FIFA World Cup",
    "italy-cup": "Coppa Italia",
    "laliga": "LaLiga",
    "uefa-euro": "UEFA European Championship",
}


def pretty_competition(slug):
    """'uefa-champions-league' -> 'UEFA Champions League'."""
    if not slug:
        return "Unknown competition"
    if slug in COMPETITION_NAMES:
        return COMPETITION_NAMES[slug]
    words = []
    for w in slug.split("-"):
        words.append(w.upper() if w in UPPER_TOKENS else w.capitalize())
    return " ".join(words)


def money(v):
    """12500000 -> '€12.5m', 750000 -> '€750k'."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    v = float(v)
    if v >= 1_000_000:
        return f"€{v / 1_000_000:.2f}".rstrip("0").rstrip(".") + "m"
    if v >= 1_000:
        return f"€{v / 1_000:.0f}k"
    return f"€{v:.0f}"


def is_missing(v):
    return v is None or (isinstance(v, float) and math.isnan(v)) or (isinstance(v, str) and v.strip() in ("", "nan"))


def plural(n, word):
    """plural(1, 'goal') -> '1 goal', plural(3, 'goal') -> '3 goals'."""
    n = n or 0
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def clean(v):
    """Strip whitespace and trailing periods from free-text fields."""
    if is_missing(v):
        return None
    return str(v).strip().rstrip(".").strip() or None


def as_date(v):
    """DATE or TIMESTAMP -> 'YYYY-MM-DD'."""
    if is_missing(v):
        return None
    return str(v)[:10]


def generic_season(season):
    """2023 -> '2023/24' (used when no competition context is available)."""
    return f"{season}/{(season + 1) % 100:02d}"


def rows_as_dicts(con, sql):
    cur = con.execute(sql)
    cols = [d[0] for d in cur.description]
    for row in cur.fetchall():
        yield dict(zip(cols, row))


def player_page(profile_url, page, season=None):
    """Swap '/profil/' in a player URL for another page type (verified manually)."""
    if not profile_url or "/profil/" not in profile_url:
        return profile_url
    url = profile_url.replace("/profil/", f"/{page}/")
    if season is not None:
        url += f"/saison/{season}"
    return url


def passage(doc_id, ptype, title, url, body_lines, metadata):
    text = "\n".join([title] + [line for line in body_lines if line])
    return {
        "doc_id": doc_id,
        "type": ptype,
        "title": title,
        "url": url,
        "text": text,
        "metadata": json.dumps(metadata, default=str, ensure_ascii=False),
    }


# ---------------------------------------------------------- lookup tables

def load_lookups(con):
    lk = {}

    lk["latest_season"] = con.execute("SELECT max(season) FROM games").fetchone()[0]

    # Competition display names; domestic competitions get their country,
    # because names collide (bundesliga = Germany L1 and Austria A1).
    lk["comp_name"] = {}
    for cid, slug, ctype, country in con.execute(
        "SELECT competition_id, name, type, country_name FROM competitions"
    ).fetchall():
        name = pretty_competition(slug)
        if country and ctype and ctype.startswith("domestic"):
            name += f" ({country})"
        lk["comp_name"][cid] = name

    # Season labels derived from match dates: competitions whose seasons
    # cross a year boundary get '2023/24', calendar-year ones get '2024'.
    lk["season_label"] = {}
    for cid, season, cross_year, first_year in con.execute("""
        WITH s AS (
            SELECT competition_id, season, min(date) AS d0, max(date) AS d1
            FROM games GROUP BY competition_id, season),
        c AS (
            SELECT competition_id, bool_or(year(d0) <> year(d1)) AS cross_year
            FROM s GROUP BY competition_id)
        SELECT s.competition_id, s.season, c.cross_year, year(s.d0)
        FROM s JOIN c USING (competition_id)
    """).fetchall():
        lk["season_label"][(cid, season)] = generic_season(season) if cross_year else str(first_year)

    # Club names: clubs table first, then names seen in games.
    lk["club_name"] = {}
    for cid, name in con.execute("""
        SELECT club_id, arg_min(name, priority) FROM (
            SELECT club_id, name, 0 AS priority FROM clubs
            UNION ALL SELECT home_club_id, home_club_name, 1 FROM games
            UNION ALL SELECT away_club_id, away_club_name, 1 FROM games
        ) WHERE name IS NOT NULL AND club_id IS NOT NULL GROUP BY club_id
    """).fetchall():
        lk["club_name"][cid] = name

    lk["player"] = {
        pid: (name, url)
        for pid, name, url in con.execute("SELECT player_id, name, url FROM players").fetchall()
    }

    # Players missing from the players table (e.g. pre-2012 internationals)
    # often still have a name in appearances or lineups.
    lk["player_fallback"] = dict(con.execute("""
        SELECT player_id, any_value(player_name) FROM (
            SELECT player_id, player_name FROM appearances
            UNION ALL SELECT player_id, player_name FROM game_lineups
        ) WHERE player_name IS NOT NULL AND player_id IS NOT NULL GROUP BY player_id
    """).fetchall())

    lk["national_team"] = dict(
        con.execute("SELECT national_team_id, name FROM national_teams").fetchall()
    )
    return lk


def label_for(lk, competition_id, season):
    return lk["season_label"].get((competition_id, season), generic_season(season))


def club(lk, club_id, fallback=None):
    return lk["club_name"].get(club_id) or fallback or "Unknown club"


def pname(lk, player_id):
    """Player name, or None if the dataset really has no name for this ID."""
    if player_id in lk["player"] and lk["player"][player_id][0]:
        return lk["player"][player_id][0]
    return lk["player_fallback"].get(player_id)


# -------------------------------------------------------- passage builders

MATCH_SQL = """
WITH goals AS (
    SELECT game_id,
           list({'minute': minute, 'player_id': player_id, 'assist_id': player_assist_id,
                 'club_id': club_id, 'description': description} ORDER BY minute) AS goals
    FROM game_events WHERE type = 'Goals' GROUP BY game_id),
reds AS (
    SELECT game_id,
           list({'minute': minute, 'player_id': player_id, 'club_id': club_id} ORDER BY minute) AS reds
    FROM game_events
    WHERE type = 'Cards'
      AND (description ILIKE '%red card%' OR description ILIKE '%second yellow%')
    GROUP BY game_id),
xi AS (
    SELECT game_id, club_id,
           list(player_name ORDER BY TRY_CAST(number AS INTEGER)) AS names,
           list(player_id) AS ids
    FROM game_lineups WHERE type = 'starting_lineup' GROUP BY game_id, club_id)
SELECT g.*, goals.goals, reds.reds,
       hx.names AS home_xi, hx.ids AS home_ids,
       ax.names AS away_xi, ax.ids AS away_ids
FROM games g
LEFT JOIN goals ON goals.game_id = g.game_id
LEFT JOIN reds  ON reds.game_id  = g.game_id
LEFT JOIN xi hx ON hx.game_id = g.game_id AND hx.club_id = g.home_club_id
LEFT JOIN xi ax ON ax.game_id = g.game_id AND ax.club_id = g.away_club_id
WHERE g.url IS NOT NULL AND g.home_club_goals IS NOT NULL
ORDER BY g.game_id
"""


def build_matches(con, lk):
    for g in rows_as_dicts(con, MATCH_SQL):
        comp = lk["comp_name"].get(g["competition_id"], pretty_competition(g["competition_id"]))
        label = label_for(lk, g["competition_id"], g["season"])
        home = club(lk, g["home_club_id"], g["home_club_name"])
        away = club(lk, g["away_club_id"], g["away_club_name"])
        hg, ag = g["home_club_goals"], g["away_club_goals"]

        title = f"{home} {hg}-{ag} {away} ({comp}, {label}, {as_date(g['date'])})"
        lines = [f"Competition: {comp}, season {label}, {g['round'] or 'round unknown'}, played on {as_date(g['date'])}."]
        agg = clean(g["aggregate"])
        show_agg = agg and agg.replace(" ", "") != f"{hg}:{ag}"
        lines.append(f"Result: {home} {hg}-{ag} {away}." + (f" Aggregate score: {agg}." if show_agg else ""))

        venue = []
        if not is_missing(g["stadium"]):
            venue.append(f"Venue: {g['stadium']}")
        if not is_missing(g["attendance"]):
            venue.append(f"attendance {int(g['attendance']):,}")
        if venue:
            lines.append(", ".join(venue) + ".")
        if not is_missing(g["referee"]):
            lines.append(f"Referee: {g['referee']}.")

        def manager(name, formation):
            if is_missing(name):
                return None
            return name + (f" ({formation})" if not is_missing(formation) else "")
        hm = manager(g["home_club_manager_name"], g["home_club_formation"])
        am = manager(g["away_club_manager_name"], g["away_club_formation"])
        if hm or am:
            lines.append(f"Managers: {home}: {hm or 'unknown'}; {away}: {am or 'unknown'}.")

        player_ids = set()
        goal_parts = []
        team_goals = defaultdict(list)  # club_id -> [(label, minute)] for the goal summary
        for e in g["goals"] or []:
            team = club(lk, e["club_id"])
            scorer = pname(lk, e["player_id"])
            player_ids.add(e["player_id"])
            desc = (e["description"] or "").lower()
            if "own-goal" in desc or "own goal" in desc:
                who = scorer or "a player whose name is not in the dataset"
                part = f"{e['minute']}' own goal by {who}, credited to {team}"
                team_goals[e["club_id"]].append((f"own goal by {scorer}" if scorer else "own goal", e["minute"]))
            else:
                article = "an" if team[:1].lower() in "aeiou" else "a"
                who = scorer or f"{article} {team} player (name not in the dataset)"
                team_goals[e["club_id"]].append((scorer or f"unnamed {team} player", e["minute"]))
                pen = " (penalty)" if "penalty" in desc else ""
                part = f"{e['minute']}' {who}{pen} for {team}"
                assist = pname(lk, e["assist_id"]) if e["assist_id"] else None
                if assist:
                    player_ids.add(e["assist_id"])
                    part += f", assist {assist}"
            goal_parts.append(part)
        # Pre-computed per-team summary, so the LLM can copy counts instead of counting itself.
        def side_summary(club_id, team_name, total):
            items = team_goals.get(club_id, [])
            grouped = {}
            for label, minute in items:
                key = (label, minute) if label.startswith("unnamed") or label == "own goal" else label
                grouped.setdefault(key, (label, []))[1].append(minute)
            parts = [f"{label} " + ", ".join(f"{m}'" for m in minutes) for label, minutes in grouped.values()]
            text = f"{team_name} {plural(total, 'goal')}"
            if parts:
                text += ": " + "; ".join(parts)
            if total and len(items) != total:
                text += f" (details recorded for only {len(items)} of {plural(total, 'goal')})"
            return text

        lines.append("Goal summary: " + side_summary(g["home_club_id"], home, hg) + ". "
                     + side_summary(g["away_club_id"], away, ag) + ".")
        lines.append("Goals in order: " + ("; ".join(goal_parts) if goal_parts else "none recorded") + ".")

        red_parts = [f"{r['minute']}' {pname(lk, r['player_id']) or 'a player whose name is not in the dataset'} "
                     f"({club(lk, r['club_id'])})" for r in (g["reds"] or [])]
        if red_parts:
            lines.append("Red cards: " + "; ".join(red_parts) + ".")

        if g["home_xi"]:
            lines.append(f"{home} starting XI: " + ", ".join(g["home_xi"]) + ".")
        if g["away_xi"]:
            lines.append(f"{away} starting XI: " + ", ".join(g["away_xi"]) + ".")
        player_ids.update(g["home_ids"] or [])
        player_ids.update(g["away_ids"] or [])
        player_ids.discard(None)

        yield passage(
            f"match:{g['game_id']}", "match", title, g["url"], lines,
            {"game_id": g["game_id"], "competition_id": g["competition_id"], "season": g["season"],
             "date": as_date(g["date"]), "home_club_id": g["home_club_id"],
             "away_club_id": g["away_club_id"], "player_ids": sorted(player_ids)},
        )


PLAYER_SEASON_SQL = """
SELECT a.player_id, g.season, a.competition_id, a.player_club_id AS club_id,
       COUNT(*) AS apps, SUM(a.goals) AS goals, SUM(a.assists) AS assists,
       SUM(a.minutes_played) AS minutes, SUM(a.yellow_cards) AS yellows,
       SUM(a.red_cards) AS reds, min(a.date) AS first_date
FROM appearances a JOIN games g ON g.game_id = a.game_id
GROUP BY a.player_id, g.season, a.competition_id, a.player_club_id
ORDER BY a.player_id, g.season, first_date
"""


def stat_line(r):
    return ", ".join([
        plural(r["apps"], "appearance"), plural(r["goals"], "goal"), plural(r["assists"], "assist"),
        plural(r["minutes"], "minute"), plural(r["yellows"], "yellow card"), plural(r["reds"], "red card"),
    ])


def build_player_seasons(con, lk):
    rows = rows_as_dicts(con, PLAYER_SEASON_SQL)
    for (player_id, season), group in groupby(rows, key=lambda r: (r["player_id"], r["season"])):
        if player_id not in lk["player"]:
            continue
        name, profile_url = lk["player"][player_id]
        if not profile_url:
            continue
        group = list(group)
        main = max(group, key=lambda r: r["apps"])
        label = label_for(lk, main["competition_id"], season)

        title = f"{name} - {label} season statistics"
        lines = [f"{name}'s appearances in the {label} season, by competition and club:"]
        tot = defaultdict(int)
        for r in group:
            comp = lk["comp_name"].get(r["competition_id"], pretty_competition(r["competition_id"]))
            lines.append(f"- {comp} with {club(lk, r['club_id'])}: {stat_line(r)}.")
            for k in ("apps", "goals", "assists", "minutes", "yellows", "reds"):
                tot[k] += r[k] or 0
        lines.append(f"Season total for {name}: {stat_line(tot)} (only competitions covered by the dataset).")
        yield passage(
            f"player_season:{player_id}:{season}", "player_season", title,
            player_page(profile_url, "leistungsdaten", season), lines,
            {"player_id": player_id, "season": season,
             "club_ids": sorted({r["club_id"] for r in group if r["club_id"] is not None}),
             "competition_ids": sorted({r["competition_id"] for r in group if r["competition_id"]})},
        )


PROFILE_SQL = """
WITH peak AS (
    SELECT player_id, arg_max(date, market_value_in_eur) AS peak_date
    FROM player_valuations GROUP BY player_id)
SELECT p.*, peak.peak_date
FROM players p LEFT JOIN peak ON peak.player_id = p.player_id
WHERE p.url IS NOT NULL
ORDER BY p.player_id
"""


def build_profiles(con, lk):
    latest = lk["latest_season"]
    for p in rows_as_dicts(con, PROFILE_SQL):
        name = p["name"]
        active = p["last_season"] is not None and p["last_season"] >= latest
        lines = []

        born = []
        if not is_missing(p["date_of_birth"]):
            born.append(f"born on {as_date(p['date_of_birth'])}")
        place = ", ".join(x for x in (clean(p["city_of_birth"]), clean(p["country_of_birth"])) if x)
        if place:
            born.append(f"in {place}")
        if born:
            lines.append(f"{name} was " + " ".join(born) + ".")
        if not is_missing(p["country_of_citizenship"]):
            lines.append(f"Citizenship: {p['country_of_citizenship']}.")

        pos = p["position"]
        if not is_missing(pos):
            sub_pos = clean(p["sub_position"])
            sub = f" ({sub_pos})" if sub_pos and sub_pos != pos else ""
            lines.append(f"Position: {pos}{sub}.")
        physical = []
        if not is_missing(p["foot"]):
            physical.append(f"preferred foot {p['foot']}")
        if not is_missing(p["height_in_cm"]) and p["height_in_cm"]:
            physical.append(f"height {p['height_in_cm']} cm")
        if physical:
            lines.append(name + ": " + ", ".join(physical) + ".")

        if p["international_caps"]:
            team = lk["national_team"].get(p["current_national_team_id"])
            team_txt = f" for {team}" if team else ""
            lines.append(f"International career{team_txt}: {plural(p['international_caps'], 'cap')}, "
                         f"{plural(p['international_goals'], 'goal')}.")

        club_name = club(lk, p["current_club_id"], p["current_club_name"])
        comp = lk["comp_name"].get(p["current_club_domestic_competition_id"])
        comp_txt = f" ({comp})" if comp else ""
        if active:
            lines.append(f"Current club: {club_name}{comp_txt}.")
            if not is_missing(p["contract_expiration_date"]):
                lines.append(f"Contract expires on {as_date(p['contract_expiration_date'])}.")
            if money(p["market_value_in_eur"]):
                lines.append(f"Current market value: {money(p['market_value_in_eur'])}.")
        else:
            last = generic_season(p["last_season"]) if p["last_season"] else "unknown"
            lines.append(f"Last recorded club: {club_name}{comp_txt}, last season in the data: {last}. "
                         f"{name} is not listed with a club in the most recent season of the data "
                         f"(may be retired or playing outside the covered leagues).")
            if money(p["market_value_in_eur"]):
                lines.append(f"Last recorded market value: {money(p['market_value_in_eur'])}.")
        if money(p["highest_market_value_in_eur"]):
            when = f" (on {as_date(p['peak_date'])})" if p["peak_date"] else ""
            lines.append(f"Highest market value: {money(p['highest_market_value_in_eur'])}{when}.")
        if clean(p["agent_name"]):
            lines.append(f"Agent: {clean(p['agent_name'])}.")

        yield passage(
            f"player_profile:{p['player_id']}", "player_profile", f"{name} - player profile",
            p["url"], lines,
            {"player_id": p["player_id"], "club_id": p["current_club_id"],
             "competition_id": p["current_club_domestic_competition_id"], "active": active},
        )


TRANSFERS_SQL = """
SELECT player_id, transfer_date, transfer_season, from_club_id, to_club_id,
       from_club_name, to_club_name, transfer_fee, market_value_in_eur
FROM transfers
ORDER BY player_id, transfer_date
"""


def fee_text(fee):
    if is_missing(fee):
        return "fee not disclosed"
    if float(fee) == 0:
        return "no fee (free transfer or loan)"
    return f"fee {money(fee)}"


def build_transfers(con, lk):
    rows = rows_as_dicts(con, TRANSFERS_SQL)
    for player_id, group in groupby(rows, key=lambda r: r["player_id"]):
        if player_id not in lk["player"]:
            continue
        name, profile_url = lk["player"][player_id]
        if not profile_url:
            continue
        group = list(group)
        lines = [f"Transfer history of {name} ({plural(len(group), 'move')}, in chronological order):"]
        club_ids = set()
        for t in group:
            src = club(lk, t["from_club_id"], t["from_club_name"])
            dst = club(lk, t["to_club_id"], t["to_club_name"])
            mv = money(t["market_value_in_eur"])
            mv_txt = f", market value at the time {mv}" if mv else ""
            season = f" ({t['transfer_season']})" if not is_missing(t["transfer_season"]) else ""
            prefix = f"- {as_date(t['transfer_date'])}{season}: "
            src_status, dst_status = src.strip().lower(), dst.strip().lower()
            if dst_status == "retired":
                lines.append(f"{prefix}{name} retired (last club: {src}){mv_txt}.")
            elif dst_status in ("without club", "career break"):
                lines.append(f"{prefix}{name} left {src} and was without a club{mv_txt}.")
            elif src_status in ("without club", "career break", "retired"):
                lines.append(f"{prefix}{name} joined {dst} as a free agent{mv_txt}.")
            else:
                lines.append(f"{prefix}{src} to {dst}, {fee_text(t['transfer_fee'])}{mv_txt}.")
            club_ids.update(x for x in (t["from_club_id"], t["to_club_id"]) if x is not None)
        yield passage(
            f"transfers:{player_id}", "transfers", f"{name} - transfer history",
            player_page(profile_url, "transfers"), lines,
            {"player_id": player_id, "club_ids": sorted(club_ids)},
        )


CLUBS_SQL = "SELECT * FROM clubs WHERE url IS NOT NULL ORDER BY club_id"


def build_clubs(con, lk):
    latest = lk["latest_season"]
    for c in rows_as_dicts(con, CLUBS_SQL):
        name = c["name"]
        comp = lk["comp_name"].get(c["domestic_competition_id"], pretty_competition(c["domestic_competition_id"]))
        inactive = c["last_season"] is not None and c["last_season"] < latest
        lines = [f"{name} last recorded league: {comp}." if inactive else f"{name} plays in {comp}."]
        if not is_missing(c["coach_name"]):
            lines.append(f"Coach: {c['coach_name']}.")
        if not is_missing(c["stadium_name"]):
            seats = f" ({int(c['stadium_seats']):,} seats)" if not is_missing(c["stadium_seats"]) else ""
            lines.append(f"Stadium: {c['stadium_name']}{seats}.")
        squad = []
        if not is_missing(c["squad_size"]):
            squad.append(f"squad size {c['squad_size']}")
        if not is_missing(c["average_age"]):
            squad.append(f"average age {c['average_age']:.1f}")
        if not is_missing(c["foreigners_number"]):
            squad.append(f"{c['foreigners_number']} foreign players")
        if not is_missing(c["national_team_players"]):
            squad.append(f"{c['national_team_players']} national team players")
        if squad:
            lines.append("Squad: " + ", ".join(squad) + ".")
        if not is_missing(c["total_market_value"]):
            lines.append(f"Total squad market value: {c['total_market_value']}.")
        net = clean(c["net_transfer_record"])
        if net:
            net = net.replace("€-", "-€")
            lines.append(f"Net transfer record (transfer income minus spending): {net}.")
        if inactive:
            lines.append(f"Note: the data for {name} was last updated in the {generic_season(c['last_season'])} season; "
                         f"the club may no longer play in a league covered by the dataset.")
        yield passage(
            f"club:{c['club_id']}", "club", f"{name} - club profile", c["url"], lines,
            {"club_id": c["club_id"], "competition_id": c["domestic_competition_id"]},
        )


BUILDERS = [
    ("match", build_matches),
    ("player_season", build_player_seasons),
    ("player_profile", build_profiles),
    ("transfers", build_transfers),
    ("club", build_clubs),
]


# -------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Build citable passages from DuckDB")
    ap.add_argument("--db", default=os.getenv("DUCKDB_PATH", "data/football.duckdb"))
    ap.add_argument("--out", default=os.getenv("PASSAGES_PATH", "data/passages.parquet"))
    ap.add_argument("--limit", type=int, default=None, help="max passages per type (for testing)")
    args = ap.parse_args()

    start = time.time()
    con = duckdb.connect(args.db, read_only=True)
    print("Loading lookup tables ...")
    lk = load_lookups(con)

    all_passages = []
    for ptype, builder in BUILDERS:
        t0 = time.time()
        items = list(islice(builder(con, lk), args.limit))
        all_passages.extend(items)
        print(f"  {ptype:<16} {len(items):>9,} passages  ({time.time() - t0:.1f}s)")
    con.close()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(all_passages)
    writer = duckdb.connect()
    writer.register("passages_df", df)
    writer.execute(f"COPY passages_df TO '{out.as_posix()}' (FORMAT parquet)")
    writer.close()

    # A few examples of each type for manual checking (open the links!)
    preview = out.with_name("passages_preview.md")
    with preview.open("w", encoding="utf-8") as f:
        for ptype, _ in BUILDERS:
            f.write(f"# {ptype}\n\n")
            for p in [x for x in all_passages if x["type"] == ptype][:3]:
                f.write(f"**{p['doc_id']}**  \n{p['url']}\n\n```\n{p['text']}\n```\n\n")

    print(f"\nTotal: {len(all_passages):,} passages in {time.time() - start:.1f}s")
    print(f"Saved: {out}")
    print(f"Preview: {preview}")


if __name__ == "__main__":
    main()
