# Portfolio case study: testing both the model and the AI reviewer

## The problem

An apparently promising biomarker can fail as soon as the study changes. An AI assistant can cite the right paper and still recommend the wrong analysis. BioInsight AI makes both failure modes visible instead of reducing them to a single score.

## What I built

- A guided walkthrough that teaches the difference between internal validation and testing on an independent cohort using simulated data.
- A cross-study modelling workflow for public GEO studies, plus local experiment tracking with MLflow.
- An evidence workspace that retrieves Europe PMC abstracts and can use local Ollama models for semantic search and drafting. Source links let the reader open the evidence and check what it says.
- An evaluation studio that scores citations, scientific verdicts, recommended analysis tools and numeric checks separately.

## Two portfolio examples

**An ML result worth showing even though it underperformed.** A fixed exploratory logistic regression trained on [GSE72267](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE72267) reached an external ROC-AUC of approximately 0.395 on [GSE6613](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE6613). The cohorts use different platforms, and this one transfer does not establish why performance was poor. I would check differences in measurement, population and outcome definition before drawing any biological conclusions. The workflow deliberately leaves the external result visible rather than tuning it until it looks better.

**A citation check is not a reasoning check.** In a documented run of the four-case benchmark, local Qwen3 4B passed all four citation and numeric checks, but selected the expected analysis tool in only two cases and gave the expected verdict in three. The answer-key replay checks the scoring logic; it is not another live model result. Four fixed cases cannot estimate accuracy on new queries.

## How I verified it

- [Core verification](VERIFICATION.md): initial external cohort transfer, live AI benchmark and limitations.
- [v1.1 checks](UX_VERIFICATION.md): beginner workflow, mobile layout, navigation and the saved-cohort regression fix.
- [Try it yourself](START_HERE.md): start with the synthetic example. Use the full workspace only for local research or a separately secured deployment.

## Next steps

Build a larger evaluation set with independent scientific review, verify cohort comparability and assess performance on more external studies. The prototype is not intended for diagnosis, treatment decisions or use with confidential samples.
