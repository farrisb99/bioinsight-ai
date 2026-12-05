# v1.1.0 usability release checks

This release changes the interface and navigation, not the scientific pipeline.

- **Automated suite:** 144 tests passed on Python 3.12. No skips. Two dependency deprecation warnings.
- **Browser walkthrough:** Chrome at 320px, 390px, 768px and 1440px. Opened the landing page, compared model scores, expanded the ROC chart, answered the evidence exercise, used an example question, inspected the source, ran answer-key replay, saved the result and opened the saved-run list. Checked the main content didn’t overflow horizontally.
- **Navigation and advanced tools:** Every primary page and all 11 advanced tools loaded in Streamlit tests. The guided step and AI test mode survive navigation; permission to run the local AI is not carried over by the test-mode selector.
- **Upgrade check:** Created a saved abstract, dataset catalogue entry and MLflow run with v1.0. Copied the data directory and reopened each entry with v1.1.
- **Evidence workflows:** Checked the empty-library state, saved-research handoff and evidence-only mode. In a separate live browser test, fetched three Europe PMC abstracts, built their meaning-based index with Nomic in the new UI, then generated a Qwen3 draft from the saved search evidence.
- **Scope:** Docker and hosting configuration are unchanged from v1.0. The browser checks run the local Streamlit app, not a deployed host. AI and scientific limitations still apply.

For setup and a first walkthrough, see [Start here](START_HERE.md). The [original v1.0 verification](VERIFICATION.md) records the stress tests and end-to-end scientific checks from that release.

## v1.1.1 saved-cohort hotfix

Fixed implicit database path resolution when loading a saved cohort. Verified the public GSE72267 and GSE6613 matrices could be saved and reopened using the implicit path. Ran the GSE72267 five-fold model evaluation and the two-cohort transfer evaluation. Added Streamlit tests that click through loading and evaluating stored synthetic cohorts in all three affected tools.
Low measured discrimination is now displayed as a scientific warning, not a software error.
