"""
Entity resolution: find the players, clubs and competitions a question mentions
and map them to database IDs, so SQL and filtered retrieval can use exact IDs.

Handles:
  - accents and spelling variants   hojlund -> Rasmus Højlund, mbappe -> Kylian Mbappé
  - club nicknames                  man utd, spurs, barca, psg
  - competition aliases             epl, la liga, ucl, world cup
  - initials of long names          awb -> Aaron Wan-Bissaka
  - a few well-known nicknames      cr7, kdb, vvd
  - typos (fuzzy matching)          dos santos aviero -> Cristiano Ronaldo
  - ambiguous surnames              prefers players who played for a club named in the
                                    question, then the most valuable player

Quick test:
    python entities.py "how many goals did awb score for man utd?"
"""
import os
import re
import sys
import unicodedata
from collections import defaultdict

import duckdb
from rapidfuzz import fuzz, process

from retrieve import season_spec, season_text

DUCKDB_PATH = os.getenv("DUCKDB_PATH", "data/football.duckdb")

# Words that must never be read as a player name on their own.
STOP = set("""
a about against age agent all an and appearance appearances are as assist assists at athletic
be been best between born by card cards career champion champions city club clubs coach compare
compared competition contract country cup cups current currently debut did do does during
english european ever every fee final first for from game games give goal goals got had has
have he head height her him his history how in into is it its last league leagues list made
man manager many market match matches me minute minutes more most much national nationality
number of oldest on or over played player players playing position real record red scored scorer
scorers score scores season seasons second semi show squad stadium stats statistics sporting
tell than that the their them they this third time times title to top total transfer transfers
trophy united value versus vs was were what when where which who whom whose why win winner wins
with won world worth year years yellow young youngest
result results happen happened happening beat beaten lose losing draw drew drawn average averages
highest lowest least fewest overall compared comparison contribute contributed contributes contribution
contributions attack attacking defence defense defending scoring assisting appearing biggest largest
smallest longest shortest attendance stadiums manager managers coached coaching played playing plays
goalkeeper striker midfielder defender forward winger position positions moves moved joined signed
assister assisters provider providers creator creators maker makers leader leaders
keeper keepers captain captains rated rating ratings champion champions
concede concedes conceded conceding scoring assisted assisting winning losing drawing beating
goalscorer goalscorers clean sheet sheets penalty penalties minutes debut debuts season's
""".split())

# nickname -> normalised full name as stored in the players table
PLAYER_ALIASES = {
    "cr7": "cristiano ronaldo", "ronaldo": "cristiano ronaldo",
    "dos santos aveiro": "cristiano ronaldo", "cristiano ronaldo dos santos aveiro": "cristiano ronaldo",
    "kdb": "kevin de bruyne", "vvd": "virgil van dijk", "taa": "trent alexander arnold",
    "messi": "lionel messi", "leo messi": "lionel messi",
}

# nickname -> words that must appear in the club's name (the most-played club wins)
CLUB_HINTS = {
    "man utd": "manchester united", "man united": "manchester united", "man u": "manchester united",
    "mufc": "manchester united", "manchester utd": "manchester united",
    "man city": "manchester city", "mcfc": "manchester city",
    "spurs": "tottenham", "wolves": "wolverhampton", "barca": "barcelona", "atleti": "atletico",
    "atletico madrid": "atletico", "psg": "paris saint germain", "juve": "juventus", "inter": "inter",
    "bayern": "bayern", "bvb": "dortmund", "dortmund": "dortmund", "gladbach": "monchengladbach",
    "leverkusen": "leverkusen", "villa": "aston villa", "newcastle": "newcastle",
    "forest": "nottingham forest", "palace": "crystal palace", "brighton": "brighton",
    "west ham": "west ham", "leicester": "leicester", "real madrid": "real madrid",
}

# alias -> (competition slug in the competitions table, country or None)
COMPETITION_ALIASES = {
    "premier league": ("premier-league", None), "epl": ("premier-league", None),
    "prem": ("premier-league", None), "english premier league": ("premier-league", None),
    "la liga": ("laliga", None), "laliga": ("laliga", None), "serie a": ("serie-a", None),
    "bundesliga": ("bundesliga", "Germany"), "ligue 1": ("ligue-1", None),
    "eredivisie": ("eredivisie", None), "liga portugal": ("liga-portugal", None),
    "primeira liga": ("liga-portugal", None),
    "champions league": ("uefa-champions-league", None), "ucl": ("uefa-champions-league", None),
    "europa league": ("uefa-europa-league", None), "uel": ("uefa-europa-league", None),
    "conference league": ("uefa-conference-league", None),
    "fa cup": ("fa-cup", None), "copa del rey": ("copa-del-rey", None), "dfb pokal": ("dfb-pokal", None),
    "coppa italia": ("italy-cup", None), "world cup": ("world-cup", None),
    "euro": ("uefa-euro", None), "euros": ("uefa-euro", None),
    "european championship": ("uefa-euro", None), "mls": ("major-league-soccer", None),
    "saudi pro league": ("saudi-pro-league", None), "super lig": ("super-lig", None),
    "scottish premiership": ("scottish-premiership", None),
    "brasileirao": ("campeonato-brasileiro-serie-a", None),
}

# Chinese names (matched on the raw question, before normalisation drops CJK characters)
CJK_CLUBS = {
    "曼联": "manchester united", "曼城": "manchester city", "利物浦": "liverpool", "阿森纳": "arsenal",
    "切尔西": "chelsea", "热刺": "tottenham", "纽卡斯尔": "newcastle", "阿斯顿维拉": "aston villa",
    "皇马": "real madrid", "皇家马德里": "real madrid", "巴萨": "barcelona", "巴塞罗那": "barcelona",
    "马竞": "atletico", "拜仁": "bayern", "多特蒙德": "dortmund", "多特": "dortmund", "勒沃库森": "leverkusen",
    "尤文": "juventus", "尤文图斯": "juventus", "国际米兰": "inter", "国米": "inter", "AC米兰": "ac milan",
    "那不勒斯": "napoli", "罗马": "roma", "巴黎圣日耳曼": "paris saint germain", "巴黎": "paris saint germain",
}
CJK_COMPETITIONS = {
    "英超": "premier league", "西甲": "la liga", "意甲": "serie a", "德甲": "bundesliga", "法甲": "ligue 1",
    "欧冠": "champions league", "欧联": "europa league", "足总杯": "fa cup", "世界杯": "world cup",
    "欧洲杯": "euro",
}

# Words dropped from club names to create short aliases ("SS Lazio S.p.A." -> "lazio").
CLUB_NOISE = set("""
fc cf ac afc sc ssc as ss us sv vfb vfl tsg rc rcd cd ud sd ca se ec fk sk nk bk if ik
club football futbol futebol calcio associazione societa sportiva s p a spa sad de do da del
regatas clube sport
""".split())

UPPER_TOKENS = {"uefa", "fa", "dfb", "knvb", "afc", "mx", "hnl", "j1", "pko", "bp", "mls"}


def norm(text):
    """Lower-case, strip accents and punctuation: 'Højlund' -> 'hojlund'."""
    if not text:
        return ""
    text = str(text).lower()
    for a, b in (("ø", "o"), ("æ", "ae"), ("œ", "oe"), ("ß", "ss"), ("ł", "l"), ("đ", "d"), ("ı", "i")):
        text = text.replace(a, b)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def short_club_name(name_norm):
    tokens = [t for t in name_norm.split() if t not in CLUB_NOISE and not t.isdigit()]
    return " ".join(tokens)


def competition_display(slug, country, ctype):
    words = [w.upper() if w in UPPER_TOKENS else w.capitalize() for w in (slug or "").split("-")]
    name = " ".join(words)
    if country and ctype and ctype.startswith("domestic"):
        name += f" ({country})"
    return name


def season_info(question):
    """(season ids, ambiguous bare years); supports ranges like 'since 2013/14'."""
    return season_spec(question)


class EntityResolver:
    def __init__(self, db_path=DUCKDB_PATH):
        self.con = duckdb.connect(db_path, read_only=True)
        cur = self.con.cursor()

        # ---- players
        self.players = {}
        self.player_alias = defaultdict(set)
        self.initials = defaultdict(set)
        self.first_names = defaultdict(set)  # used only together with a club named in the question
        full_name = defaultdict(set)
        for pid, name, first, last, pop, url in cur.execute("""
            SELECT player_id, name, first_name, last_name, COALESCE(highest_market_value_in_eur, 0), url
            FROM players WHERE name IS NOT NULL
        """).fetchall():
            self.players[pid] = {"id": pid, "name": name, "url": url, "pop": pop or 0}
            full = norm(name)
            if not full:
                continue
            full_name[full].add(pid)
            self.player_alias[full].add(pid)
            first_n = norm(first)
            if first_n and " " not in first_n and len(first_n) >= 3:
                self.first_names[first_n].add(pid)
            last_n = norm(last)
            if last_n and last_n != full:
                self.player_alias[last_n].add(pid)
            last_tokens = last_n.split()
            if len(last_tokens) > 1 and len(last_tokens[-1]) >= 5:
                self.player_alias[last_tokens[-1]].add(pid)  # "wan bissaka" -> also "bissaka"
            parts = [x for x in re.split(r"[\s\-]+", name) if x]
            if len(parts) >= 3:
                ini = norm("".join(x[0] for x in parts))
                if len(ini) >= 3 and ini not in STOP:
                    self.initials[ini].add(pid)
        for alias, target in PLAYER_ALIASES.items():
            if target in full_name:
                self.player_alias[alias] |= full_name[target]
        self.player_keys = list(self.player_alias)

        # ---- clubs (clubs table first, then names seen in games)
        self.clubs = {}
        for cid, name in cur.execute("""
            SELECT club_id, arg_min(name, priority) FROM (
                SELECT club_id, name, 0 AS priority FROM clubs
                UNION ALL SELECT home_club_id, home_club_name, 1 FROM games
                UNION ALL SELECT away_club_id, away_club_name, 1 FROM games
            ) WHERE name IS NOT NULL AND club_id IS NOT NULL GROUP BY club_id
        """).fetchall():
            self.clubs[cid] = {"id": cid, "name": name, "url": None, "games": 0}
        for cid, url in cur.execute("SELECT club_id, url FROM clubs").fetchall():
            if cid in self.clubs:
                self.clubs[cid]["url"] = url
        for cid, n in cur.execute("SELECT club_id, COUNT(*) FROM club_games GROUP BY club_id").fetchall():
            if cid in self.clubs:
                self.clubs[cid]["games"] = n

        self.club_alias = defaultdict(set)
        for cid, c in self.clubs.items():
            n = norm(c["name"])
            self.club_alias[n].add(cid)
            short = short_club_name(n)
            if short and short != n and len(short) >= 3:
                self.club_alias[short].add(cid)
        # first significant word of a club name ("tottenham" for Tottenham Hotspur), only when
        # it points to a single club ("manchester" is skipped: United and City)
        first_word = defaultdict(set)
        for cid, c in self.clubs.items():
            words = short_club_name(norm(c["name"])).split()
            if words and len(words[0]) >= 5 and words[0] not in STOP:
                first_word[words[0]].add(cid)
        for word, ids in first_word.items():
            if len(ids) == 1 and word not in self.club_alias:
                self.club_alias[word] |= ids
        for alias, hint in CLUB_HINTS.items():
            pattern = re.compile(rf"\b{re.escape(hint)}\b")
            ids = {cid for cid, c in self.clubs.items() if pattern.search(norm(c["name"]))}
            if ids:
                self.club_alias[alias] |= ids
        self.club_keys = list(self.club_alias)

        # ---- competitions
        self.competitions = {}
        slug_to_ids = defaultdict(list)
        for cid, slug, country, ctype, url in cur.execute(
            "SELECT competition_id, name, country_name, type, url FROM competitions"
        ).fetchall():
            self.competitions[cid] = {"id": cid, "name": competition_display(slug, country, ctype), "url": url}
            slug_to_ids[slug].append((cid, country))
        self.comp_alias = defaultdict(set)
        for slug, items in slug_to_ids.items():
            if len(items) == 1:  # skip colliding names (bundesliga, superliga, premier-liga)
                self.comp_alias[norm(slug)].add(items[0][0])
        for alias, (slug, country) in COMPETITION_ALIASES.items():
            for cid, c_country in slug_to_ids.get(slug, []):
                if country is None or c_country == country:
                    self.comp_alias[alias] = {cid}
                    break

    # ------------------------------------------------------------ resolve

    def _played_for(self, ids, club_ids):
        """The subset of player ids with at least one appearance for one of the clubs."""
        if not ids or not club_ids:
            return set()
        ids = list(ids)
        rows = self.con.cursor().execute(
            f"SELECT DISTINCT player_id FROM appearances WHERE player_id IN ({', '.join('?' * len(ids))}) "
            f"AND player_club_id IN ({', '.join('?' * len(club_ids))})",
            ids + list(club_ids),
        ).fetchall()
        return {r[0] for r in rows}

    def _fuzzy_player(self, span, cutoff, club_ids):
        """Best fuzzy player match; ties are broken by the club named in the question."""
        matches = process.extract(span, self.player_keys, scorer=fuzz.ratio, score_cutoff=cutoff, limit=5)
        if not matches:
            return None
        if club_ids:
            best_score = matches[0][1]
            for key, score, _ in matches:
                if score >= best_score - 3 and self._played_for(self.player_alias[key], club_ids):
                    return self.player_alias[key]
        return self.player_alias[matches[0][0]]

    def _pick_player(self, ids, club_ids):
        ids = set(ids)
        if len(ids) > 1 and club_ids:
            played = self._played_for(ids, club_ids)
            if played:
                ids = played
        ranked = sorted(ids, key=lambda i: self.players[i]["pop"], reverse=True)
        return ranked[0], [self.players[i]["name"] for i in ranked[1:4]]

    def find(self, question):
        tokens = norm(question).split()
        n = len(tokens)
        used = [False] * n
        found = []  # (position, kind, candidate ids, matched text)

        def free(i, j):
            return not any(used[i:j])

        def take(i, j, kind, ids):
            for k in range(i, j):
                used[k] = True
            found.append((i, kind, ids, " ".join(tokens[i:j])))

        def spans(sizes):
            for size in sizes:
                for i in range(n - size + 1):
                    if free(i, i + size):
                        yield i, i + size, " ".join(tokens[i:i + size])

        def edges_ok(i, j):
            return tokens[i] not in STOP and tokens[j - 1] not in STOP

        # 1. multi-word competitions and clubs (may contain common words: "man utd", "fa cup")
        for i, j, span in spans((4, 3, 2)):
            if free(i, j) and span in self.comp_alias:
                take(i, j, "competition", self.comp_alias[span])
            elif free(i, j) and span in self.club_alias:
                take(i, j, "club", self.club_alias[span])
        club_ids_so_far = lambda: [cid for _, kind, ids, _ in found if kind == "club"
                                   for cid in [max(ids, key=lambda c: self.clubs[c]["games"])]]
        # 2. multi-word player names: exact 4/3 words, then fuzzy 4/3 words (typos in full
        #    names, e.g. "dos santos aviero"), then exact 2 words - longer matches first
        for i, j, span in spans((4, 3)):
            if free(i, j) and edges_ok(i, j) and span in self.player_alias:
                take(i, j, "player", self.player_alias[span])
        for i, j, span in spans((4, 3)):
            if free(i, j) and edges_ok(i, j):
                ids = self._fuzzy_player(span, 88, club_ids_so_far())
                if ids:
                    take(i, j, "player", ids)
        for i, j, span in spans((2,)):
            if free(i, j) and edges_ok(i, j) and span in self.player_alias:
                take(i, j, "player", self.player_alias[span])
        # 3a. single words: competitions and clubs first, so a club named anywhere in the
        #     question can disambiguate player names
        for i, j, span in spans((1,)):
            if not free(i, j) or len(span) < 3:
                continue
            if span in self.comp_alias:
                take(i, j, "competition", self.comp_alias[span])
            elif span not in STOP and span in self.club_alias:
                # a word that is both a club and a player ("everton") is read as the club when the
                # club is a regular one in the data; otherwise the player step decides
                big_club = max(self.clubs[c]["games"] for c in self.club_alias[span]) >= 100
                if span not in self.player_alias or big_club:
                    take(i, j, "club", self.club_alias[span])
        # 3b. single words: players (surname, single-name players, first name + club, initials)
        for i, j, span in spans((1,)):
            if not free(i, j) or len(span) < 3 or span in STOP:
                continue
            clubs_now = club_ids_so_far()
            exact = self.player_alias.get(span)
            by_first = self._played_for(self.first_names.get(span, ()), clubs_now) if clubs_now else set()
            if exact and (not clubs_now or self._played_for(exact, clubs_now)):
                take(i, j, "player", exact)
            elif by_first:  # "rasmus" + Manchester United -> Rasmus Højlund
                take(i, j, "player", by_first)
            elif exact:
                take(i, j, "player", exact)
            elif span in self.club_alias:
                take(i, j, "club", self.club_alias[span])
            elif span in self.initials:
                ids = {p for p in self.initials[span] if self.players[p]["pop"] >= 5_000_000}
                if ids:
                    take(i, j, "player", ids)
        # 4. fuzzy matching for typos (clubs, then players)
        for i, j, span in spans((3, 2, 1)):
            if not free(i, j) or not edges_ok(i, j):
                continue
            if j - i == 1 and len(span) < 6:
                continue
            cutoff = 88  # single words too: common English words must not become surnames
            m = process.extractOne(span, self.club_keys, scorer=fuzz.ratio, score_cutoff=cutoff + 2)
            if m:
                take(i, j, "club", self.club_alias[m[0]])
                continue
            ids = self._fuzzy_player(span, cutoff, club_ids_so_far())
            if ids:
                take(i, j, "player", ids)

        # Chinese names: longest first, so 皇家马德里 wins over shorter overlaps
        cjk_hits = []
        for table, kind in ((CJK_COMPETITIONS, "competition"), (CJK_CLUBS, "club")):
            for zh in sorted(table, key=len, reverse=True):
                pos = question.find(zh)
                if pos >= 0 and not any(a <= pos < b for a, b, _ in cjk_hits):
                    cjk_hits.append((pos, pos + len(zh), (kind, table[zh], zh)))
        for pos, _, (kind, key, zh) in cjk_hits:
            if kind == "competition" and key in self.comp_alias:
                found.append((-1000 + pos, "competition", self.comp_alias[key], zh))
            elif kind == "club":
                ids = self.club_alias.get(key)
                if not ids:
                    pattern = re.compile(rf"\b{re.escape(key)}\b")
                    ids = {cid for cid, c in self.clubs.items() if pattern.search(norm(c["name"]))}
                if ids:
                    found.append((-1000 + pos, "club", ids, zh))

        found.sort(key=lambda f: f[0])
        result = {"players": [], "clubs": [], "competitions": []}
        seen = set()
        for _, kind, ids, text in found:
            if kind == "club":
                cid = max(ids, key=lambda c: self.clubs[c]["games"])
                if ("club", cid) not in seen:
                    seen.add(("club", cid))
                    result["clubs"].append({**self.clubs[cid], "matched": text})
            elif kind == "competition":
                cid = next(iter(ids))
                if ("comp", cid) not in seen:
                    seen.add(("comp", cid))
                    result["competitions"].append({**self.competitions[cid], "matched": text})
        club_ids = [c["id"] for c in result["clubs"]]
        for _, kind, ids, text in found:
            if kind != "player":
                continue
            pid, others = self._pick_player(ids, club_ids)
            if ("player", pid) not in seen:
                seen.add(("player", pid))
                p = self.players[pid]
                result["players"].append({"id": pid, "name": p["name"], "url": p["url"],
                                          "matched": text, "alternatives": others})
        result["seasons"], result["bare_years"] = season_info(question)
        return result


def describe(entities):
    """One line per entity, for prompts and the UI."""
    lines = []
    for p in entities["players"]:
        alt = f" (other candidates: {', '.join(p['alternatives'])})" if p["alternatives"] else ""
        lines.append(f"Player: {p['name']} (player_id={p['id']}, matched '{p['matched']}'){alt}")
    for c in entities["clubs"]:
        lines.append(f"Club: {c['name']} (club_id={c['id']}, matched '{c['matched']}')")
    for c in entities["competitions"]:
        lines.append(f"Competition: {c['name']} (competition_id='{c['id']}', matched '{c['matched']}')")
    if entities["seasons"]:
        seasons = entities["seasons"]
        if len(seasons) > 3:
            labels = f"{season_text(seasons)} (season ids {seasons[0]}-{min(seasons[-1], 2030)})"
        else:
            labels = ", ".join(f"{s} (= {s}/{(s + 1) % 100:02d})" for s in seasons)
        extra = " - from a bare year, so ambiguous" if entities["bare_years"] else ""
        lines.append(f"Seasons: {labels}{extra}")
    return lines or ["(no players, clubs, competitions or seasons recognised)"]


if __name__ == "__main__":
    resolver = EntityResolver()
    for line in describe(resolver.find(" ".join(sys.argv[1:]))):
        print(line)
