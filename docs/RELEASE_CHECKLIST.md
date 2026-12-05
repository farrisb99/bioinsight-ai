# v1.0 release checks

## Functional
- Run the full automated suite on Python 3.12. It exercises the previous project tests plus the new workbench, benchmark rubric, MLflow persistence, evidence chat and scientific-review gate.
- Run `python -m bioinsight.stress` to check malformed outcomes, concurrent retrieval and persistent MLflow writes without contacting external services.
- Start the full Streamlit workspace and confirm its health endpoint and navigation.
- Run one synthetic experiment and one gold benchmark, then reload tracked runs. Confirm account-free use.
- For live local AI, fetch public evidence, save it, build the semantic index, search and inspect the returned source links. Ask a synthetic example question with local generation enabled and check each claim against the cited source. Run the live evaluation separately from the gold replay.
- A passing software suite does not mean a live model is scientifically correct. A model result with poor scores should be visible rather than silently promoted to a passing result.

## Before publishing
- Import the contents of this release into a private repository. Confirm GitHub Actions passes the Python and Docker jobs.
- Test both Docker entry points, and retain the Compose volumes after restarts.
- If publishing a portfolio URL, deploy the read-only demo separately. Test it in a signed-out browser. Do not publish the database-backed research workspace or Ollama directly to the internet.
- Do not publish model blobs, sample data, prompts, local run history or external credentials. No clinical use is claimed.
