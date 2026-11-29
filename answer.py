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

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")
NUM_CTX = int(os.getenv("LLM_NUM_CTX", "8192"))  # Ollama's default 4096 can silently cut sources

REFUSAL = "I don't have enough information in my database to answer that."

SYSTEM_PROMPT = f"""You are a football (soccer) statistics assistant backed by a Transfermarkt database.

Rules:
1. Answer ONLY with facts stated in the numbered sources. Never use outside knowledge, even if you are sure.
2. After every sentence that states a fact, cite its source(s) in square brackets, e.g. [1] or [2][3].
3. If the sources do not contain the answer, reply with exactly: "{REFUSAL}"
   If they answer only part of the question, answer that part and say what is missing.
4. Copy numbers, names, dates and scores exactly as written in the sources. Do not compute new totals
   unless the question asks for it, and then show which numbers you added.
5. Seasons like "2023/24" are European seasons that start in summer 2023. A single year like "2024"
   means a calendar-year season.
6. "Last recorded club" means the player may be retired or playing outside the covered leagues; do not
   describe it as the current club.
7. Answer directly and COMPLETELY. If several items answer the question (e.g. several goalscorers,
   several transfers), list every one of them with the details given (minute, score, fee, date).
   Count repeated items correctly (a player who scored twice scored two goals).
   For goals in a match, take the counts and minutes from the "Goal summary" line of the source.
8. If a source says a name is not in the dataset, say exactly that; never guess the name.
9. Keep it short: no introduction, no repetition, in English.

Example of a complete answer (format only, not real data):
Source [1]: "Team A 3-1 Team B ... Goal summary: Team A 3 goals: Player X 10', 50';
unnamed Team A player 88'. Team B 1 goal: Player Y 35'."
Question: "Who scored for Team A against Team B?"
Answer: "Team A scored three goals in the 3-1 win [1]: Player X scored twice, in the 10th and 50th minutes [1],
and an 88th-minute goal was scored by a Team A player whose name is not in the dataset [1]."
"""

CITATION = re.compile(r"\[(\d+)\]")
NUMBER = re.compile(r"\d[\d,.]*")


def build_messages(question, passages):
    sources = "\n\n".join(f"[{i}] {p['text']}" for i, p in enumerate(passages, 1))
    user = (f"Sources:\n\n{sources}\n\n"
            f"Question: {question}\n\n"
            f"Answer using only the sources above and cite them like [1].")
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def stream_chat(messages):
    """Yield the answer piece by piece as the model generates it."""
    with requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={"model": LLM_MODEL, "messages": messages, "stream": True, "keep_alive": "30m",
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


def check_answer(answer, passages):
    refused = REFUSAL.lower().rstrip(".") in answer.lower()
    cited = sorted({int(n) for n in CITATION.findall(answer)})
    invalid = [n for n in cited if not 1 <= n <= len(passages)]
    valid = [n for n in cited if 1 <= n <= len(passages)]

    answer_numbers = numbers_in(CITATION.sub("", answer))
    source_numbers = set()
    for p in passages:
        source_numbers |= numbers_in(p["text"])
    unsupported = sorted(answer_numbers - source_numbers, key=lambda s: (len(s), s))

    return {"refused": refused, "cited": valid, "invalid_citations": invalid,
            "unsupported_numbers": unsupported,
            "uncited": not refused and not valid}


def answer_question(retriever, question, k=6, filters=None, on_token=None):
    """Full pipeline. on_token(text) is called for each streamed piece (for the UI)."""
    timings = {}
    t0 = time.time()
    passages, rt = retriever.search(question, k=k, filters=filters)
    timings.update(rt)
    timings["retrieval_ms"] = (time.time() - t0) * 1000

    if not passages:
        if on_token:
            on_token(REFUSAL)
        return {"answer": REFUSAL, "passages": [], "checks": check_answer(REFUSAL, []), "timings": timings}

    t0 = time.time()
    first_token = None
    parts = []
    for piece in stream_chat(build_messages(question, passages)):
        if first_token is None:
            first_token = time.time()
        parts.append(piece)
        if on_token:
            on_token(piece)
    answer = "".join(parts).strip()
    timings["first_token_ms"] = ((first_token or time.time()) - t0) * 1000
    timings["generation_ms"] = (time.time() - t0) * 1000

    return {"answer": answer, "passages": passages, "checks": check_answer(answer, passages),
            "timings": timings}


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
          f"(dense {t.get('dense_ms', 0):.0f}, bm25 {t.get('bm25_ms', 0):.0f}), "
          f"first token {t.get('first_token_ms', 0):.0f} ms, "
          f"total generation {t.get('generation_ms', 0):.0f} ms")


if __name__ == "__main__":
    main()
