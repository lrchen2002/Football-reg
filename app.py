"""
Streamlit front end for the football RAG system.

Run:
    streamlit run app.py
Then open http://localhost:8501
"""
import os
import re

import duckdb
import streamlit as st

from pipeline import Pipeline

DUCKDB_PATH = os.getenv("DUCKDB_PATH", "data/football.duckdb")

EXAMPLES = [
    "Who scored more goals for Man Utd, Antony or Sancho?",
    "Top 5 scorers in the 2023/24 Premier League",
    "Who scored for Germany against Costa Rica at the 2006 World Cup?",
    "How many goals did Miroslav Klose score for Lazio in the 2012/13 season?",
    "What is James Milner's transfer history?",
    "Which stadium does AC Milan play in, and who is the coach?",
    "Who won the 1998 World Cup?",
]

COVERAGE = """
**Data:** Transfermarkt, via the Kaggle dataset *davidcariboo/player-scores*.

**Coverage:** major European leagues and cups from the 2012/13 season;
selected other leagues (MLS, Brasileirão, J1, K League, Saudi Pro League, ...) from 2024;
World Cups and Euros. Not included: league cups, youth/reserve teams, women's football,
and stats such as xG, shots or passes.

Answers use **only** this database. Every fact is linked to its Transfermarkt page.
"""

st.set_page_config(page_title="Football RAG", page_icon="⚽", layout="wide")


@st.cache_resource(show_spinner="Loading the models, search indexes and database (first start can take a minute) ...")
def get_pipeline():
    pipe = Pipeline()
    try:
        pipe.warm_up()
    except Exception:
        pass  # the first question will load the models instead
    return pipe


@st.cache_data
def data_meta():
    try:
        con = duckdb.connect(DUCKDB_PATH, read_only=True)
        meta = dict(con.execute("SELECT key, value FROM data_meta").fetchall())
        con.close()
        return meta
    except Exception:
        return {}


def link_citations(answer, passages):
    """Turn [2] into a clickable link to source 2's Transfermarkt page."""
    def repl(m):
        n = int(m.group(1))
        if 1 <= n <= len(passages) and passages[n - 1].get("url"):
            return f"[\\[{n}\\]]({passages[n - 1]['url']})"
        return m.group(0)
    # escape $ so Streamlit does not treat amounts as LaTeX
    return re.sub(r"\[(\d+)\]", repl, answer.replace("$", r"\$"))


def render_details(result):
    """Warnings, timings and the list of sources under an answer."""
    checks, timings, passages = result["checks"], result["timings"], result["passages"]

    if checks.get("unsupported_numbers"):
        st.warning("Could not find these numbers in the sources, please verify: "
                   + ", ".join(checks["unsupported_numbers"]))
    if checks.get("unsupported_names"):
        st.error("These names do not appear in any source; this part of the answer may be wrong: "
                 + ", ".join(checks["unsupported_names"]))
    for n, listed, total in checks.get("incomplete_lists", []):
        st.info(f"The answer lists only {listed} of {total} transfers; the full history is in source [{n}].")
    if checks.get("invalid_citations"):
        st.warning("The answer cited sources that do not exist: "
                   + ", ".join(map(str, checks["invalid_citations"])))
    if checks.get("refused"):
        st.info("This may be outside the database: it covers major European leagues and cups from "
                "2012/13, selected other leagues (MLS, Brasileirão, J1, K League, Saudi Pro League, ...) "
                "from 2024, and World Cups/Euros - not league cups, youth/reserve teams or women's football, "
                "and no detailed stats such as tackles, shots or xG. "
                "Try rephrasing with a full player or club name.")
    if checks.get("repaired_citations"):
        st.info(f"{checks['repaired_citations']} citation(s) pointed to the wrong source "
                f"and were corrected automatically.")
    if checks.get("uncited"):
        st.warning("This answer has no citations; treat it with caution.")

    if result.get("route"):
        how = {"sql": "database query (" + result["plan"].get("intent", "") + ")",
               "hybrid": "database query (" + result["plan"].get("intent", "") + ") + filtered text search",
               }.get(result["route"], "text search over match reports and profiles")
        st.caption(f"Answered with: {how}")
    if result.get("note"):
        st.caption(result["note"])
    recognised = [l for l in (result.get("entities") or []) if not l.startswith("(no ")]
    if recognised or result.get("sql"):
        with st.expander("How this was answered"):
            if recognised:
                st.code("\n".join(recognised), language=None)
            if result.get("sql"):
                st.code(result["sql"], language="sql")
    if timings:
        st.caption(
            f"Lookup {timings.get('retrieval_ms', 0):.0f} ms · "
            f"first token {timings.get('first_token_ms', 0) / 1000:.1f} s · "
            f"total {(timings.get('retrieval_ms', 0) + timings.get('generation_ms', 0)) / 1000:.1f} s"
        )

    if not passages:
        return
    cited = set(checks.get("cited", []))
    if checks.get("refused"):
        title = f"Searched passages ({len(passages)}, none answered the question)"
    else:
        title = f"Sources ({len(cited)} cited of {len(passages)})"
    with st.expander(title, expanded=not checks.get("refused")):
        for i, p in enumerate(passages, 1):
            mark = "✅ cited" if i in cited else "not cited"
            st.markdown(f"**[{i}]** [{p['title']}]({p['url']}) · *{p['type']}* · {mark}")
            with st.popover("Show passage"):
                st.text(p["text"])


def show_message(msg):
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            st.markdown(link_citations(msg["answer"], msg["passages"]))
            render_details(msg)


def ask(question, k):
    # the previous question as the system understood it, so chained follow-ups
    # ("What about his assists?" then "How did he do against Tottenham?") keep the same player
    previous = next((m.get("resolved_question") or m.get("content") for m in reversed(st.session_state.messages)
                     if m["role"] == "assistant" and m.get("resolved_question")), None)
    if previous is None:
        previous = next((m["content"] for m in reversed(st.session_state.messages) if m["role"] == "user"), None)
    st.session_state.messages.append({"role": "user", "content": question})
    show_message(st.session_state.messages[-1])

    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.markdown("_Searching the database ..._")
        pieces = []

        def on_token(t):
            pieces.append(t)
            placeholder.markdown("".join(pieces).replace("$", r"\$") + " ▌")

        try:
            result = get_pipeline().ask(question, k=k, on_token=on_token, previous_question=previous)
        except Exception as e:
            placeholder.error(f"Something went wrong: {e}. Are Ollama and Qdrant running?")
            return
        placeholder.markdown(link_citations(result["answer"], result["passages"]))
        render_details(result)

    st.session_state.messages.append({"role": "assistant", **result})


# ------------------------------------------------------------------ layout

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("⚽ Football RAG")
    st.markdown(COVERAGE)
    meta = data_meta()
    if meta.get("downloaded_at"):
        st.caption(f"Data snapshot: {meta['downloaded_at']}")

    k = st.slider("Passages given to the model", 3, 10, 6)

    st.subheader("Try an example")
    for q in EXAMPLES:
        if st.button(q, use_container_width=True):
            st.session_state.pending = q

    if st.button("Clear chat", type="secondary"):
        st.session_state.messages = []
        st.rerun()

st.title("Football Q&A, grounded in Transfermarkt data")
get_pipeline()  # load models at page load, not on the first question
st.caption("Ask about players, matches, transfers or clubs. Click a [number] to open its source.")

for msg in st.session_state.messages:
    show_message(msg)

question = st.chat_input("e.g. Who scored in the 2014 World Cup final?")
if not question and st.session_state.get("pending"):
    question = st.session_state.pop("pending")
if question:
    ask(question.strip(), k)
