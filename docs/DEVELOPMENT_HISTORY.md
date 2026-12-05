# BioInsight AI — v0.11.1

Independent research software prototype for evaluating biomarker reproducibility across studies. Not for clinical use. The initial disease focus is Parkinson’s disease. No UKHSA data, software or endorsement is used.

## Run locally (Linux, Python 3.11 or 3.12)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m streamlit run app.py
```

If `venv` is missing on Ubuntu/Kubuntu, install `python3-venv` via apt. Run commands from the extracted project directory. Open the local address printed by Streamlit. No API key is needed for this version; Europe PMC search needs internet access. Dependency ranges are initial constraints, not a fully locked environment.

## Implemented
- Candidate public GEO cohort registry with source links.
- GEO study-level metadata retrieval by accession, strict SOFT parsing, source and timestamp tracking, raw response SHA-256, and JSON/text export. Sample-level metadata and submitted expression values can now be ingested from supported GEO Series Matrix files.
- Reproducible **synthetic** train/holdout/external-cohort demonstration comparing dummy and logistic-regression models; fixed decision threshold and no fitted preprocessing on external data.
- ROC curves, metrics export and read-only Europe PMC search.
- Automated core tests, including a mocked literature response.

- Expression data explorer: discover compressed GEO Series Matrix files, import a single matrix, retain repeated sample annotation fields, align sample accessions, preserve feature IDs and missing values, report duplicates and missingness, preview measurements and export metadata, audit and provenance. No automatic phenotype inference or preprocessing. The input file is hashed; only the parsed data are retained in session memory, not persisted on disk.

## Test the v0.3 update
Start with GSE72267, then inspect GSE6613 and GSE99039 separately. Larger files can use considerable memory; limits are 100 MiB compressed, 350 MiB expanded and 50 million cells. Not all GEO studies publish a compatible Series Matrix. Feature identifiers are not necessarily gene identifiers. Sample annotations are unverified submitter data. The importer uses strict alignment and numeric parsing; unexpected formats fail explicitly. The automated tests use small constructed fixtures and mocked downloads; the live import and UI must be tested locally.

## Next milestone
1. Review the retrieved GEO study records and original publications. Confirm sample-level phenotype, units, platform, preprocessing, replicate handling and inclusion/exclusion criteria.
2. Freeze a data dictionary and eligibility manifest; record accession and version, checksum, data licences and exclusions.
3. Use Python and SQL to ingest real expression and metadata, harmonise gene IDs across platforms, and audit missingness and duplicates. Freeze discovery and independent external cohorts before modelling. Do not fit normalisation or select features using validation labels.
4. Build a transparent ML baseline with within-discovery cross-validation, then external evaluation and uncertainty intervals. Document limitations including batch effects and confounding.
5. Add tool-calling LLM workflow for literature retrieval and structured interpretation, with source checks, human review, and evaluation. Do not allow an LLM to invent metrics or execute arbitrary code.
6. Track experiments, add CI, deploy a public demo, and document costs, intended users and limitations.

## Sources
- https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE99039
- https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE6613
- https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE72267
- https://europepmc.org/RestfulWebService
- https://scikit-learn.org/stable/common_pitfalls.html

The synthetic metrics are software demonstrations, not scientific evidence. The project has no LLM, RAG, real expression-based model training or cloud deployment yet. GEO retrieval uses the documented accession display endpoint: https://www.ncbi.nlm.nih.gov/geo/info/download.html. The SHA-256 identifies the original response bytes; the text export is decoded UTF-8 and may not be byte-identical. The UI and live API must be checked locally; tests exercise the model, matrix parsing and mocked GEO/Europe PMC responses. NCBI Series Matrix retrieval documentation: https://www.ncbi.nlm.nih.gov/geo/info/geo_paccess.html.

## v0.4: persistent scientific database
Save a loaded matrix from Expression data explorer, then open Scientific database. SQLite is included with Python. Local data reside in `data/bioinsight.sqlite3`; do not commit this file. The database retains file provenance, sample IDs, sample annotations, feature row identity and submitted values, including SQL NULL for missing values. Identical file versions are not reimported. Query templates use bound parameters. The prototype limits saves to 5 million cells per matrix. It does not yet harmonise platforms or establish participant independence.

## v0.5: scientific analytics studio
Load a saved cohort, select an explicit metadata field and two exact annotation values, confirm the groups and run exploratory analysis. PCA uses up to 500 highest-variance complete features by default; optional standardisation is for PCA only. Welch two-sided tests compare means on the submitted scale, excluding incomplete or zero within-group variance rows. Benjamini–Hochberg adjustment covers all finite tested p-values. No transformation, participant-independence checks, covariate adjustment or platform harmonisation is automatic. The ranked heatmap uses the same group labels and is descriptive, not validation. Export results and the analysis manifest (source hash, group selection, sample exclusions, PCA settings and test policy). All ML remains synthetic. SciPy is installed as a scikit-learn dependency. No database migration is needed. UI needs local testing.

### v0.6 — exploratory machine learning studio
Load a saved matrix, verify the outcome and positive/negative classes, and optionally identify a verified participant-ID annotation for grouped splits. The fixed five-fold evaluation compares a prior dummy classifier and regularised logistic regression using up to 100 training-only highest-variance features and training-only standardisation. No tuning, clinical predictions, or external validation. Missing measurements are rejected in this version. Mean and SD of per-fold metrics, pooled descriptive ROC, out-of-fold predictions, feature selections and provenance are exportable. Previously inspected data are not a blinded validation cohort; upstream preprocessing, sample relatedness and confounding remain unresolved. Do not use v0.5 group-ranked probes as model inputs. Source study for GSE72267: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE72267 (one control failed QC); original paper https://doi.org/10.1186/s12864-015-2058-3 used different methods. No database migration required.

## v0.7: Cross-study transfer lab
Fixed exploratory GSE72267 (GPL571) → GSE6613 (GPL96). Save both datasets, inspect exact healthy and Parkinson labels (exclude neurological disease controls), review and run. Unique shared probe identifiers define the panel, and each sample is transformed independently to fractional average ranks. This is a separate model from v0.6 because the submitted studies used different preprocessing (RMA vs MAS5). The training-only feature selection, scaling and fixed model are fit on the development cohort, never on external measurements or labels. This is not proof of assay compatibility or independent clinical validation; repeated participants, confounders, and upstream preprocessing remain unverified. Do not tune on external results. The full audit includes exact probe panel and sample IDs. SQLite 5M cell cap remains unchanged.

## v0.8 — Explainable AI / model failure debugging

In Cross-study transfer lab, load the same two dataset versions, confirm the same labels and rerun the unchanged fixed evaluation. Scroll below the transfer results to Explainable AI. This update explains the model fitted during that run; it does not load a previously persisted fitted model. No new dependencies are required.

The linear interventional SHAP formula is implemented directly in NumPy in selected standardised rank-feature space: `phi_j = beta_j * (z_j - mean_training_z_j)` and `base = intercept + beta @ mean_training_z`. The sum reconstructs the model log-odds; applying sigmoid reconstructs its class-1 score. Only development samples define the background. See https://shap.readthedocs.io/en/stable/generated/shap.LinearExplainer.html for the linear formulation. This is not an integration of the SHAP Python package, a correlation-aware explanation, or an attribution to the raw probe measurements before ranking. Rank features are dependent. Development global attributions are in-sample descriptive values, not validation metrics. External attribution summaries describe the observed external cohort and must not be used to tune against it. No causal, clinical or biomarker validity is claimed.

Global importance, individual sample explanations, attribution shift comparison and JSON/CSV exports are provided. Additivity and unchanged predictions are regression-tested. The external cohort is already examined and is no longer untouched for future model changes. Run `python -m pytest -q` from your project directory (52 tests expected). Do not overwrite the data folder. The UI has not been run in the build environment.

### v0.9: Scientific AI research assistant
Free mode retrieves up to 25 Europe PMC records with abstracts, deduplicates, and ranks using local sparse TF-IDF vectors and cosine similarity. Up to five matching abstracts are displayed. Optional semantic ranking uses OpenAI `text-embedding-3-small`; optional cited synthesis uses the Responses API (default `gpt-4.1-mini`). Set `OPENAI_API_KEY` in the terminal environment before starting Streamlit; never commit credentials. Paid requests require explicit approval. Only public abstract text, user question and optionally aggregate local transfer results are sent, not expression matrices or sample IDs. Results are in memory and exportable as JSON; no persistent vector database yet. Citation checks enforce existing IDs, not semantic entailment. Abstract retrieval is not systematic review, and local outputs are exploratory. Never use clinical or confidential data. No agents in this version.

## v0.10 — bounded scientific research workflow

The v0.9 evidence assistant now applies an explicit required-topic lexical filter before ranking. The new Scientific research workflow lab executes research, evidence critic, model assessment and reporting nodes. A conditional edge retries a user-approved alternative query once when fewer than three abstracts remain. This is a heuristic for review readiness, not a measure of evidence quality. No LLM is involved in routing; optional paid cited synthesis is a separate human-approved step. This is a foundation for agentic AI, not autonomous multi-agent reasoning.

Install optional LangGraph with `python -m pip install -r requirements-agent.txt`. If unavailable, the same node logic runs via the Python fallback. Test with `python -m pytest -q`; graph equivalence is skipped when LangGraph is absent. The workflow does not retrain models, transmit raw samples, or automatically draw clinical conclusions. Live APIs, UI, and LangGraph execution require local verification. The existing database is not modified.

## v0.11 — focused retrieval and bounded LLM tool calling

The workflow lab now offers a default optional lexical concept gate requiring blood, expression and classification/biomarker concepts in addition to disease topic matching. This is a heuristic, not claim verification. The workflow trace records concept matches. Local aggregate evidence must come from a completed transfer run in the same browser session; the checkbox defaults to inclusion for a new run. No model retraining occurs in the workflow.

After human review of a sufficient evidence packet, the optional paid agent uses Chat Completions function calling to select from four read-only tools: literature, aggregate model metrics, aggregate feature attributions and review limitations. At most four distinct tool calls and five API requests per run; unknown or repeated tools and nonempty arguments are rejected. Only citation IDs returned by tools are accepted. The final response still requires claim-level human review. The existing LangGraph retrieval workflow remains separate from this model-driven tool loop; this is not yet a multi-agent implementation. No extra dependencies. Set OPENAI_API_KEY in the launching shell for paid calls; do not commit credentials or use confidential data. API billing is separate. Free retrieval and LangGraph workflow remain usable without a key.

Testing: 73 tests passed, one LangGraph integration test skipped in the build environment. Agent API responses are mocked; live OpenAI and Streamlit UI execution are unverified. Run python -m pytest -q locally.

## v0.11.1: local Ollama tool calling
Install Ollama from https://ollama.com/download/linux and run `ollama pull qwen3:4b`. In Scientific research workflow lab, review the evidence, select Ollama as Agent provider, check connection and approve local inference. Native /api/chat uses only loopback, with proxies and redirects disabled. Four distinct read-only tools and five requests maximum. No per-token API charges. Context is set to 16384; smaller machines may be slow or run out of memory. Live model behaviour must be tested locally. Existing paid synthesis and OpenAI agent remain optional. Citation IDs are checked, not claim entailment.


## v0.11.2: local generation recovery
Local Ollama starts with a 2048-token generation budget and the existing 16384-token context. If a completed API response reports `done_reason=length`, the partial response is discarded and that request is retried once per investigation with a 4096-token limit. Maximum six requests (five normal plus one retry) and four distinct tools. Other incomplete responses stop immediately; repeated truncation stops with diagnostic counts. No tool executes from a truncated response. The prompt requests shorter claims and distinguishes ROC-AUC from accuracy. Existing citation validation remains. No database change, new model or dependency. Test locally; mock tests cannot establish live Qwen performance.

## v0.11.3: Europe PMC network resilience

The shared literature client now allows 10 seconds for connection and 45 seconds for reading, with one retry after a two-second delay for timeout, connection failure or HTTP 500/502/503/504. It does not retry HTTP 400/403/429. Persistent failures are reported explicitly and do not create evidence or trigger inference. No change to Ollama, the scientific database, search ranking, or model settings. Timeouts are socket timeouts, not an absolute workflow deadline. Mock tests cover success, transient failure, repeated failure and non-retryable statuses. Live server availability remains unverified.

## v0.11.4: structured local tool planning and model-only diagnostic

Default local agent mode asks Ollama for a schema-constrained JSON list of tools, validates every name and executes only those read-only tools, then requests a separate schema-constrained synthesis. This is LLM-selected structured routing, not native function calling. Native mode remains available for comparison. Two model requests per run, maximum four tools; no arbitrary arguments or writes. Model-only diagnostic in the workflow lab requires a local transfer run and approval but no literature server. It uses 4096-token context for both requests; full synthesis retains 16384. The model-only result is explicitly limited to local aggregate evidence. No change to database or ML settings. Citation ID membership is checked; scientific claim support still requires human review. Mock tests cover invalid tool plans, unread sources, truncation, and local-only mode. Live Qwen and UI still require verification.

## v0.12 — Local scientific agent review lab

A new offline, model-only LangGraph workflow separates the existing two-step structured tool-planning author from a separate LLM critic and a deterministic human-review gate. No paid API or literature request is made by this page. Run the cross-study evaluation first in the same Streamlit session. Select Scientific agent review lab, LangGraph, qwen3:4b and approve local inference. The author selects read-only tools and drafts claims; the critic gets explicit aggregate source values and reviews each claim as supported, contradicted or insufficient evidence. The gate never automatically approves any draft. The review uses the same model in a separate call, so critic agreement is not independent scientific proof. Source tables and audit JSON are provided for human comparison. The structured author now labels external and development SHAP values explicitly to reduce cohort confusion. Existing pages and data are unchanged. No additional dependencies; the optional graph integration requires the already installed LangGraph. Tests simulate API outputs, not live model scientific competence.


## v0.12.1 — claim-by-claim critic reliability

The critic now reviews one claim per schema-constrained local request. Python assigns claim IDs, and each response must contain exactly an allowed verdict and a nonempty reason of at most 600 characters. One retry across the entire investigation is allowed for incomplete or invalid model output. A failed claim is labelled review unavailable, not supported or contradicted. A local service failure stops subsequent critic requests. Maximum eight model requests per team run (two author, five critic, one retry). The 4096-token context is unchanged. All claims remain unverified and human review is required. The UI retains valid reviews, explicit failure diagnostics and audit JSON. No new dependencies, no data changes. Tests use mocked Ollama responses; live inference, UI and LangGraph are not verified in the build environment. Run `python -m pytest -q` locally.

## v0.13 — Persistent scientific knowledge base

Install the local embedding model once with `ollama pull nomic-embed-text:v1.5` (approximately 274 MB). Start the Streamlit app as before. In Scientific knowledge base, retrieve public Europe PMC abstracts, build or refresh the vector index, and search the saved collection with semantic or lexical retrieval. Lexical retrieval requires no Ollama service. Semantic retrieval and optional Qwen3 synthesis use loopback only; live literature retrieval requires internet. Select three to five relevant articles and approve local inference to run the existing structured tool-planning agent. The separate author/critic review lab remains unchanged and model-only. The knowledge database is `data/knowledge.sqlite3`, separate from the expression database. Records are deduplicated by article URL, with changed records replacing previous content and invalidating their vectors. A saved record contains the query and timestamp of its last content-changing retrieval; identical reimports do not modify it. Indexes use normalized 768-dimensional vectors, bounded text chunks, model digest, content hash, and exact cosine similarity with best-chunk aggregation. This is a small-scale vector store, not a dedicated vector engine or full-text systematic review. Abstract text can be truncated by upstream retrieval; scores do not prove relevance or claim support. Live embedding service and UI require local verification. No clinical use.
