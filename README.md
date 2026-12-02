# Football Q&A grounded in Transfermarkt data

A retrieval-augmented question-answering system for football (soccer). It answers only from a
Transfermarkt database and links every fact to the exact Transfermarkt page it came from.

- **Descriptive questions** (match details, transfer histories, player profiles) use hybrid
  retrieval: dense vectors (bge-m3, Qdrant) + BM25 (DuckDB), merged with reciprocal rank fusion.
- **Calculations** (career totals, comparisons, rankings, head-to-head, club records) use SQL:
  parameterised templates for common intents, and validated LLM-written SQL for the rest.
- **Hybrid questions** ("the top scorer of X - what is his transfer history?") run SQL first,
  then retrieval filtered by the IDs SQL found.
- A local LLM (qwen2.5:7b via Ollama) writes the answer with numbered citations; the answer is
  then checked (citations, numbers, names, list completeness, SQL figures) and repaired or
  rebuilt from the database when needed. Questions the data cannot answer are refused.

All models run locally; no external API is used.

## Data

Transfermarkt data from the Kaggle dataset
[davidcariboo/player-scores](https://www.kaggle.com/datasets/davidcariboo/player-scores)
(source project: [dcaribou/transfermarkt-datasets](https://github.com/dcaribou/transfermarkt-datasets)):
50k players, 89k matches, 1.9M appearances, 1.3M match events, 175k transfers, 656k market
valuations. They are turned into 261k citable passages. The download date is recorded in
`data/raw/DOWNLOADED_AT`.

Coverage: major European leagues and cups from 2012/13, selected other leagues from 2024,
World Cups and Euros. Not included: league cups, youth/reserve teams, women's football,
detailed stats (tackles, shots, xG).

## Run with Docker (Linux host with an NVIDIA GPU)

Requirements: Docker with the NVIDIA Container Toolkit (`./setup_vm.sh` installs both on a
GCP Deep Learning VM), and a Kaggle API token in `~/.kaggle/kaggle.json`.

```bash
git clone https://github.com/lrchen2002/Football-reg.git
cd Football-reg
./setup_vm.sh                                   # once per machine; log out and in afterwards
./download_data.sh                              # Transfermarkt CSVs -> data/raw
docker compose --profile setup run --rm setup   # models, database, passages, embeddings, indexes
docker compose up -d                            # start the app
```

Open `http://<server-ip>:8501`. The setup step is resumable and skips finished steps; embedding
261k passages takes roughly 30-60 minutes on a single L4/T4 GPU.

## Run locally without Docker (development)

Python 3.13, [Ollama](https://ollama.com) and the [Qdrant](https://github.com/qdrant/qdrant/releases)
binary (v1.20.2), then:

```bash
python -m venv .venv && .venv\Scripts\activate      # Windows
pip install -r requirements.txt
ollama pull qwen2.5:7b && ollama pull bge-m3
python setup_all.py                                  # same steps as the Docker setup
streamlit run app.py
```

## Code

| File | Purpose |
|---|---|
| `load_duckdb.py` | Load the CSVs into DuckDB; export the schema |
| `build_passages.py` | Turn rows into passages (match reports, player seasons, profiles, transfers, clubs) with record IDs and URLs |
| `embed_passages.py` | Embed passages with bge-m3 (resumable, chunked) |
| `build_index.py` | Build the Qdrant vector index and the DuckDB BM25 index |
| `retrieve.py` | Hybrid retrieval with ID and season filters, RRF fusion |
| `entities.py` | Map players, clubs, competitions and seasons in a question to database IDs |
| `sql_qa.py` | SQL templates and validated free-form SQL |
| `pipeline.py` | Router (retrieval / SQL / hybrid), follow-up search, answer verification |
| `answer.py` | Grounded generation with citations; citation repair and answer checks |
| `app.py` | Streamlit front end |
| `evaluate.py` | Automated evaluation with database ground truth |
| `setup_all.py` | One-command setup used by Docker |

## Evaluation

`python evaluate.py` generates questions from the database (player goals, top scorers, match
results), adds out-of-coverage questions that must be refused and hand-written hard cases, and
writes `data/eval/summary.md`.
