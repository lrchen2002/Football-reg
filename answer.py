"""
Grounded answer generation: retrieve passages, ask the local LLM to answer
ONLY from them with numbered citations, then check the answer.

Checks after generation (anti-hallucination):
  - citations must point to sources that were actually given
  - every number in the answer must appear in the cited/retrieved sources
    (numbers that do not are flagged as possibly unsupported)

Quick test from the command line:
    python answer.py "How many goals did Klose score for Lazio in 2012/13?"
    python answer.py "Who won the 2014 World Cup final?" -k 8
"""
import argparse
import json
import os
import re
import time

import requests

from retrieve import Retriever

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")
NUM_CTX = int(os.getenv("LLM_NUM_CTX", "8192"))  # Ollama's default 4096 can silently cut sources

REFUSAL = "I don't have enough information in my database to answer that."

SYSTEM_PROMPT = f"""You are a football (soccer) statistics assistant backed by a Transfermarkt database.

Rules:
1. Answer ONLY with facts stated in the numbered sources. Never use outside knowledge, even if you are sure.
2. After every sentence that states a fact, cite its source(s) in square brackets, e.g. [1] or [2][3].
   The number MUST be the number of the source that contains that fact. Never cite a source just
   because it is listed first; check which source the fact actually comes from.
3. If the sources do not contain the answer, reply with exactly: "{REFUSAL}"
   If they answer only part of the question, answer that part and say what is missing.
4. Copy numbers, names, dates and scores exactly as written in the sources. Do not compute new totals
   unless the question asks for it, and then show which numbers you added.
   Career or multi-season totals: the sources may NOT include every season. Only give a total if the
   sources clearly cover the whole period; otherwise list the seasons you have, say the total covers
   only those seasons, and that other seasons may be missing from these sources.
5. Seasons like "2023/24" are European seasons that start in summer 2023. A single year like "2024"
   means a calendar-year season.
6. "Last recorded club" means the player may be retired or playing outside the covered leagues; do not
   describe it as the current club.
7. Answer directly and COMPLETELY. If several items answer the question (e.g. several goalscorers,
   several transfers), list every one of them with the details given (minute, score, fee, date).
   Count repeated items correctly (a player who scored twice scored two goals).
   For goals in a match, take the counts and minutes from the "Goal summary" line of the source.
8. If a source says a name is not in the dataset, say exactly that; never guess the name.
   For a player's season statistics, unless the question names one competition, give the SEASON TOTAL
   first and then the breakdown by competition, and say clearly which number belongs to which competition.
   Mention that the total only includes competitions covered by the dataset (e.g. league cups may be missing).
9. Keep it short: no introduction, no repetition, no LaTeX or math notation (write plain text).
   Do not compute averages or rates yourself: use the "Per appearance" figures given in the sources.
   Answer in the same language as the question
   (keep player, club and competition names as written in the sources).
10. Sources starting with "Database query result" are exact figures computed over the whole database.
   Use their TOTAL lines for totals, comparisons and rankings, and keep their notes about which seasons
   and competitions are covered.
12. Never call a match the opening, first, last, final, biggest or most recent one unless a source says so
   or a "Database query result" ranks it that way. If the question asks for such a match and the sources
   do not identify it, say that the sources do not show which match it was.
11. A source starting with "Database check" explains why something asked about does not exist (e.g. a
   player cannot play against his own club). Do NOT refuse in that case: answer what the other sources
   show, then state the check as the answer to that part, with its citation.

Example of a complete answer (format only, not real data):
Source [1]: "Team A 3-1 Team B ... Goal summary: Team A 3 goals: Player X 10', 50';
unnamed Team A player 88'. Team B 1 goal: Player Y 35'."
Question: "Who scored for Team A against Team B?"
Answer: "Team A scored three goals in the 3-1 win [1]: Player X scored twice, in the 10th and 50th minutes [1],
and an 88th-minute goal was scored by a Team A player whose name is not in the dataset [1]."
"""

CITATION = re.compile(r"\[(\d+)\]")
# two or more capitalised words in a row: "Bukayo Saka", "Kylian Mbappé", "Real Madrid"
PROPER_NAME = re.compile(r"\b[A-ZÀ-Ý][\w'’\-]+(?:\s+(?:de|van|der|da|dos|del|di|le|la|von)?\s*[A-ZÀ-Ý][\w'’\-]+)+")
NUMBER = re.compile(r"\d[\d,.]*")


def prompt_text(passage):
    """Passage text as shown to the LLM.

    For player-season passages the season total is moved right under the title,
    so the model reads the total before the per-competition lines (a 7B model
    tends to answer with the first number it sees). The stored passage and its
    embedding are unchanged.
    """
    text = passage["text"]
    if passage.get("type") == "transfers":
        lines = text.split("\n")
        moves = sum(1 for l in lines if l.startswith("- "))
        cue = (f"(If the question asks for this player's transfer history, list ALL {moves} moves below in "
               f"order, not only some of them.)")
        return "\n".join(lines[:2] + [cue] + lines[2:])
    if passage.get("type") != "player_season":
        return text
    lines = text.split("\n")
    totals = [l for l in lines if l.startswith("Season total")]
    if not totals:
        return text
    rest = [l for l in lines if not l.startswith("Season total")]
    # Name the club in the total line when the player had only one club that season:
    # questions say "for Manchester United", and the model otherwise picks the first
    # line mentioning that club (usually just the league).
    clubs = {m.group(1) for l in rest if (m := re.match(r"- .+? with (.+?): ", l))}
    head, _, stats = totals[0].partition(": ")
    name = head.replace("Season total for", "").strip()
    club_txt = f" with {next(iter(clubs))}" if len(clubs) == 1 else ""
    total = f"SEASON TOTAL for {name}{club_txt} (all competitions in the dataset): {stats}"
    return "\n".join([rest[0], total] + rest[1:])


def build_messages(question, passages, notes=None):
    sources = "\n\n".join(f"Source [{i}]:\n{prompt_text(p)}" for i, p in enumerate(passages, 1))
    note_text = f"{notes}\n\n" if notes else ""
    user = (f"Sources:\n\n{sources}\n\n"
            f"{note_text}"
            f"Question: {question}\n\n"
            f"Answer using only the sources above and cite them like [1].")
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def stream_chat(messages):
    """Yield the answer piece by piece as the model generates it."""
    with requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={"model": LLM_MODEL, "messages": messages, "stream": True, "keep_alive": "24h",
              "options": {"temperature": 0, "num_ctx": NUM_CTX}},
        stream=True, timeout=300,
    ) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            piece = chunk.get("message", {}).get("content", "")
            if piece:
                yield piece
            if chunk.get("done"):
                break


def numbers_in(text):
    """Set of normalised numbers in a text: '1,234' -> '1234', '09' -> '9', '2.50' -> '2.5'."""
    found = set()
    for raw in NUMBER.findall(text):
        n = raw.rstrip(".,").replace(",", "")
        if not n:
            continue
        if "." in n:
            n = n.rstrip("0").rstrip(".")
        n = n.lstrip("0") or "0"
        found.add(n)
    return found


STOPWORDS = set("""the and for with from that this was were has had have his her its their into
than then there what which who whom when where while about after before over under also only
not but are been being season goals goal match club player players team fee""".split())
WORD = re.compile(r"[a-zà-ÿ]{3,}")
SEGMENT = re.compile(r"[^\n]+?(?:(?<=[.!?])(?=\s)|$)", re.M)


def key_terms(text):
    """Numbers and content words used to compare a sentence with a source."""
    lowered = CITATION.sub("", text).lower()
    words = {w for w in WORD.findall(lowered) if w not in STOPWORDS}
    return words | numbers_in(lowered)


def repair_citations(answer, passages, margin=0.25):
    """Re-point citations whose source does not contain the sentence's facts.

    For each sentence with citations: if the cited source shares few of the
    sentence's numbers/words and another source shares clearly more, cite that
    one instead. Returns (new_answer, number_of_repairs).
    """
    if not passages:
        return answer, 0
    source_terms = [key_terms(p["text"]) for p in passages]
    repairs = 0

    def fix(segment):
        nonlocal repairs
        cited = [int(n) for n in CITATION.findall(segment)]
        terms = key_terms(segment)
        if not cited or not terms:
            return segment
        coverage = [len(terms & st) / len(terms) for st in source_terms]
        best = max(range(len(passages)), key=lambda i: coverage[i])
        cited_cov = max((coverage[n - 1] for n in cited if 1 <= n <= len(passages)), default=0.0)
        valid = [n for n in dict.fromkeys(cited) if 1 <= n <= len(passages)]
        if coverage[best] - cited_cov >= margin and (best + 1) not in valid:
            keep = [best + 1]                      # wrong source cited: point to the best one
        else:
            # several sources cited: drop those that do not contain the sentence's facts
            keep = [n for n in valid if coverage[n - 1] >= 0.5 and coverage[n - 1] >= coverage[best] - margin]
            keep = keep or [best + 1]
        # a comparison draws on several sources: cite every source that clearly supports it
        supporting = [i + 1 for i in range(len(passages))
                      if coverage[i] >= 0.4 and coverage[i] >= coverage[best] - 0.1]
        if len(supporting) > 1 and set(keep) & set(supporting):
            keep = sorted(set(keep) | set(supporting))
        if keep == valid:
            return segment
        repairs += 1
        fixed = re.sub(r"\s+([.!?;:。！？；：])", r"\1", CITATION.sub("", segment)).strip()
        marks = "".join(f"[{n}]" for n in keep)
        # put the citation before the final punctuation if there is one
        if fixed and fixed[-1] in ".!?;:。！？；：":
            return f"{fixed[:-1]} {marks}{fixed[-1]}"
        return f"{fixed} {marks}"

    new_lines = []
    for line in answer.split("\n"):
        # citations written after the sentence end ("...2 goals. [1]", "...进2球。[1]")
        # belong to that sentence: move them in front of the punctuation first
        line = re.sub(r"([.!?。！？；])((?:\s*\[\d+\])+)", lambda m: m.group(2).strip() + m.group(1), line)
        parts = re.split(r"(?<=[.!?])\s+(?=\S)|(?<=[。！？；])", line)
        new_lines.append(" ".join(fix(part).strip() for part in parts if part.strip()))
    return "\n".join(new_lines), repairs


def _fold(text):
    import unicodedata
    text = unicodedata.normalize("NFKD", text.lower())
    return " ".join("".join(c for c in text if not unicodedata.combining(c)).replace("ø", "o").split())


def names_not_in_sources(answer, passages, question=""):
    """Proper names in the answer that appear in none of the sources (e.g. a player the
    model attached to someone else's data). Names the user wrote in the question
    ("Man Utd") are not invented by the model, so they are allowed too."""
    sources = _fold(" ".join(p["text"] + " " + p.get("title", "") for p in passages) + " " + question)
    missing = []
    for name in PROPER_NAME.findall(CITATION.sub("", answer)):
        name = name.strip(" -'’")
        # possessives: "Manchester United's" -> "Manchester United"
        words = [re.sub(r"['’]s$", "", w) for w in name.split()]
        # ignore sentence starters like "The Premier League" by dropping a leading common word
        if words and words[0].lower() in {"the", "in", "on", "at", "for", "with", "however", "this", "these", "his", "her"}:
            words = words[1:]
        while words and words[-1].lower() in {"the", "in", "on", "at", "for", "with", "and", "this", "his", "her",
                                              "however", "according", "between", "against"}:
            words = words[:-1]
        if len(words) < 2:
            continue
        candidate = " ".join(words)
        if _fold(candidate) not in sources and candidate not in missing:
            missing.append(candidate)
    return missing


DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def incomplete_lists(answer, passages, cited):
    """Cited transfer histories that the answer lists only partly: [(source no., listed, total)]."""
    found = set(DATE.findall(answer))
    result = []
    for n in cited:
        p = passages[n - 1]
        if p.get("type") != "transfers":
            continue
        dates = [d for line in p["text"].split("\n") if line.startswith("- ") for d in DATE.findall(line)[:1]]
        listed = sum(1 for d in dates if d in found)
        if 2 <= listed < len(dates):
            result.append((n, listed, len(dates)))
    return result


HISTORY_QUESTION = re.compile(r"transfer history|all (?:of )?(?:his |her |the )?transfers|career moves|"
                              r"every transfer|转会(?:历史|经历|史|记录)", re.I)
LIST_ITEM = re.compile(r"^\s*[-*•]\s+")


def complete_lists(question, answer, passages):
    """If a transfer-history question got only part of a cited history, replace the listed
    moves with the full list from the source (copied verbatim). Returns (answer, fixed)."""
    if not HISTORY_QUESTION.search(question):
        return answer, 0
    fixed = 0
    cited = sorted({int(n) for n in CITATION.findall(answer) if 1 <= int(n) <= len(passages)})
    for n, listed, total in incomplete_lists(answer, passages, cited):
        source_moves = [l for l in passages[n - 1]["text"].split("\n") if l.startswith("- ")]
        dates = {d for l in source_moves for d in DATE.findall(l)[:1]}
        lines = answer.split("\n")
        idx = [i for i, l in enumerate(lines) if LIST_ITEM.match(l) and set(DATE.findall(l)) & dates]
        if not idx:
            continue
        full = source_moves[:-1] + [source_moves[-1].rstrip(".") + f". [{n}]"]
        lines = lines[:idx[0]] + full + lines[idx[-1] + 1:]
        answer = "\n".join(lines)
        fixed += 1
    return answer, fixed


ORDINAL = re.compile(r"\b(\d+)(st|nd|rd|th)\b")


def fix_ordinals(text):
    """Correct ordinal suffixes written by the model ("113rd" -> "113th")."""
    def repl(m):
        n = int(m.group(1))
        suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
        return m.group(1) + suffix
    return ORDINAL.sub(repl, text)


def check_answer(answer, passages, question=""):
    refused = REFUSAL.lower().rstrip(".") in answer.lower()
    cited = sorted({int(n) for n in CITATION.findall(answer)})
    invalid = [n for n in cited if not 1 <= n <= len(passages)]
    valid = [n for n in cited if 1 <= n <= len(passages)]

    answer_numbers = set() if refused else numbers_in(CITATION.sub("", answer))
    source_numbers = set()
    for p in passages:
        source_numbers |= numbers_in(p["text"])
    unsupported = sorted(answer_numbers - source_numbers, key=lambda s: (len(s), s))

    return {"refused": refused, "cited": valid, "invalid_citations": invalid,
            "unsupported_numbers": unsupported,
            "unsupported_names": [] if refused else names_not_in_sources(answer, passages, question),
            "incomplete_lists": [] if refused else incomplete_lists(answer, passages, valid),
            "uncited": not refused and not valid}


def answer_question(retriever, question, k=6, filters=None, on_token=None):
    """Retrieval + generation. on_token(text) is called for each streamed piece (for the UI)."""
    timings = {}
    t0 = time.time()
    passages, rt = retriever.search(question, k=k, filters=filters)
    timings.update(rt)
    timings["retrieval_ms"] = (time.time() - t0) * 1000
    return generate(question, passages, on_token=on_token, timings=timings)


def generate(question, passages, on_token=None, timings=None, notes=None):
    """Answer from the given passages (retrieved text or SQL results), then repair and check."""
    timings = {} if timings is None else timings
    if not passages:
        if on_token:
            on_token(REFUSAL)
        return {"answer": REFUSAL, "passages": [], "checks": check_answer(REFUSAL, [], question), "timings": timings}

    t0 = time.time()
    first_token = None
    parts = []
    for piece in stream_chat(build_messages(question, passages, notes)):
        if first_token is None:
            first_token = time.time()
        parts.append(piece)
        if on_token:
            on_token(piece)
    answer = fix_ordinals("".join(parts).strip())
    repairs = 0
    if REFUSAL.lower().rstrip(".") in answer.lower():
        # a refusal must not cite anything
        answer = re.sub(r"\s+([.!?])", r"\1", CITATION.sub("", answer)).strip()
    else:
        answer, repairs = repair_citations(answer, passages)
        answer, completed = complete_lists(question, answer, passages)
        repairs += completed
    timings["first_token_ms"] = ((first_token or time.time()) - t0) * 1000
    timings["generation_ms"] = (time.time() - t0) * 1000

    checks = check_answer(answer, passages, question)
    checks["repaired_citations"] = repairs
    return {"answer": answer, "passages": passages, "checks": checks, "timings": timings}


def main():
    ap = argparse.ArgumentParser(description="Ask a question end to end")
    ap.add_argument("question")
    ap.add_argument("-k", type=int, default=6, help="number of passages given to the LLM")
    args = ap.parse_args()

    retriever = Retriever()
    print("\nAnswer:\n")
    result = answer_question(retriever, args.question, k=args.k,
                             on_token=lambda t: print(t, end="", flush=True))
    print("\n")

    checks = result["checks"]
    if checks.get("repaired_citations"):
        print(f"({checks['repaired_citations']} citation(s) corrected automatically; final answer:)\n")
        print(result["answer"] + "\n")
    print("Sources given to the model:")
    for i, p in enumerate(result["passages"], 1):
        mark = "*" if i in checks["cited"] else " "
        print(f" {mark}[{i}] {p['title']}\n      {p['url']}")
    print("  (* = cited in the answer)\n")

    print("Checks:")
    print(f"  refused: {checks['refused']}")
    print(f"  invalid citations: {checks['invalid_citations'] or 'none'}")
    print(f"  numbers not found in sources: {checks['unsupported_numbers'] or 'none'}")
    if checks["uncited"]:
        print("  WARNING: answer has no citations")

    t = result["timings"]
    print(f"\nTimings: retrieval {t['retrieval_ms']:.0f} ms "
          f"(embed {t.get('embed_ms', 0):.0f}, qdrant {t.get('qdrant_ms', 0):.0f}, bm25 {t.get('bm25_ms', 0):.0f}), "
          f"first token {t.get('first_token_ms', 0):.0f} ms, "
          f"total generation {t.get('generation_ms', 0):.0f} ms")


if __name__ == "__main__":
    main()
