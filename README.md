# BioInsight AI

**Do biomarker models hold up on a new cohort? Do AI answers hold up against their sources?**

BioInsight AI is a local-first research prototype for exploring both questions. It pairs cross-study machine learning with an evidence copilot and a small benchmark that checks the AI's scientific reasoning. It is not a diagnostic tool or a substitute for a systematic review.

## Start here

Click **Start the guided example** to try two simulated cohorts and check an AI claim against its source. It takes no API key, no account and no Ollama setup. The entry point is `portfolio_demo.py`; follow the [preview instructions below](#first-time-here).

## What I tested

- **Cross-study transfer:** A fixed exploratory logistic regression transferred from the public Parkinson’s cohort GSE72267 to GSE6613 with an external ROC-AUC of about **0.395** in the documented run. It did not generalise in that test. The result is not a clinical performance estimate.
- **AI evaluation:** On four fixed cases, the documented Qwen3 4B run gave **4/4 correct citation checks**, but only **2/4 correct tool choices**. Supported citations and sound scientific decisions are separate checks.
- **Software verification:** **148 automated tests passed** on Python 3.12. I also reloaded both public cohorts after fixing the shared cohort-loading bug in v1.1.1 and reran the modelling workflows.

Read the [case study](docs/CASE_STUDY.md) for how the experiments were designed, what the results mean and what remains unproven.

## First time here?

Open the app and click **Start the guided example**. You’ll compare the same model on two simulated groups, judge an AI claim against its source, and see where to go next. This needs no account, model download, public dataset or API key. The in-app **Help & glossary** explains unfamiliar terms. See [the beginner guide](docs/START_HERE.md) for exact steps and common fixes.

There are two ways to run BioInsight:

- **Full tool:** use `app.py` for saved evidence, AI evaluation, experiment tracking and the research workspace.
- **Read-only portfolio preview:** use `portfolio_demo.py` for the offline walkthrough only. It can be hosted separately without exposing your work.

To run only the preview locally:

~~~sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run portfolio_demo.py
~~~

## Run the full research workspace

Use Python 3.12. Extract this release in a **new folder**, then run these commands from the folder containing `app.py`:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-agent.txt -r requirements-mlops.txt
python -m pytest -q
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. The main navigation is:

| Page | When to use it |
|---|---|
| **Guided example** | First visit: see what changes when a model is tested on a different group, then check an AI claim. |
| **Ask about evidence** | Read sample sources or saved abstracts; optionally ask local Qwen3 to draft and critique a cited answer. |
| **Saved research** | Fetch public abstracts from Europe PMC, search them, or optionally build a meaning-based search index with Nomic. |
| **Test the AI** | Replay a small answer key to check scoring, or measure what Qwen3 gets right and wrong on those same cases. |
| **Saved runs** | Compare results logged on your computer with MLflow. |
| **Advanced tools** | Find datasets, run cross-study modelling, inspect model results or run the original AI research workflows. |
| **Help & glossary** | Find plain-English definitions and model setup steps. |

The [beginner guide](docs/START_HERE.md) explains what does and doesn’t require Ollama and how to preserve your files when updating. The original v1.0 tools and database formats are retained; this release is a navigation, teaching and presentation update. It does **not** change the underlying benchmark or make the AI-generated evidence more accurate.

### What the roadmap delivered

| Milestone | Feature |
|---|---|
| v0.14 | Versioned AI Evaluation Studio with gold replay and optional live Ollama critic scoring; fixed retrieval check; citation, tool selection, numeric and unsupported-endorsement checks; JSON export and timings/token counts |
| v0.15 | Persistent local MLflow run history for benchmarks, synthetic ML and aggregate cross-study transfer results, with parameter/metric export |
| v0.16 | Multi-turn evidence copilot with lexical/semantic retrieval, optional locally generated draft, citation allowlist, a separate optional scientific critic, abstention and a resettable session |
| v0.17 | Grouped workspaces, guided overview and consistent Streamlit theme |
| v1.0 | One complete source release, GitHub Actions, Docker demo and full builds, and local/hosted deployment instructions |

The full app also preserves the earlier data ingestion, analytics, cross-study modelling, feature attribution, literature search, knowledge base and human-review workflows. The [development history](docs/DEVELOPMENT_HISTORY.md) explains their assumptions. The benchmark is small and exploratory. It measures performance on fixed specialist scenarios, not general model accuracy or clinical utility. Real public study files are fetched separately; no patient matrices, user histories or saved databases are included. SQLite databases live under `data/` and should not be committed. If you want to migrate prior runs, back up and copy just your own `data/` into your new local folder after checking it does not contain confidential material.

## Deployment

### Full workspace: local or self-hosted

```sh
docker compose up --build -d
```

Open `http://127.0.0.1:8501`. For local AI features inside Docker:

```sh
docker compose --profile ai up --build -d
docker compose exec ollama ollama pull nomic-embed-text:v1.5
docker compose exec ollama ollama pull qwen3:4b
```

The two services share a loopback so the app can reach Ollama without publishing its port. The full workspace has persistent data and is a single-user research app with no built-in accounts or isolation. Keep its port on localhost, or use a separately configured authenticated gateway on an approved host; do not expose the raw workspace or Ollama to the internet. Omit `--volumes` from `docker compose down` to retain data.

### Public portfolio preview

Use **`portfolio_demo.py`**, not `app.py`, as the [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) entry point. Select the repo, branch and Python 3.12. No secrets are needed. The public demo is a separate, offline, read-only preview. It does not access your full workspace, databases or conversational history.

Or build/run the demo container:

```sh
docker build --target demo -t bioinsight-ai-demo .
docker run --rm -p 127.0.0.1:8501:8501 bioinsight-ai-demo
```

Choose visibility and a reuse licence before publishing source. Keep credentials, data and logs out of Git. This is an independent portfolio project, with no UKHSA endorsement.
