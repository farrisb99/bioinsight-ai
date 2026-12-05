# v1.0.0 verification

This is a local software release, not a clinical or production qualification.

| Check | Observed result |
|---|---|
| Automated regression suite | 140 passed on Python 3.12; no skips. Two upstream deprecation warnings. |
| Fault-injection stress check | 1,000 malformed evaluation outputs rejected. |
| Concurrent persistence stress check | 32 searches against 250 synthetic abstracts and 32 MLflow writes, using eight workers. All run IDs and metrics were retained and read back. |
| Desktop and mobile UI | Rendered in Chrome at 1440px and 390px, both with working navigation into Evaluation Studio and a completed gold replay. |
| Live GEO transfer | Downloaded and parsed both public Series Matrices, inspected exact cohort labels, and ran fixed exploratory transfer. Logistic regression external ROC-AUC was approximately 0.395, not a clinical validation result. |
| Live evidence workflow | Europe PMC returned 24 abstracts. Nomic indexed three saved records and returned three semantic matches. Qwen3 returned a supported, source-linked draft for the synthetic shift example. |
| Live Qwen3 4B benchmark | 4/4 well-formed responses, 4/4 correct citations, 4/4 correct numeric checks, 3/4 correct verdicts, 2/4 correct tool choices and zero unsupported endorsements on four fixed cases. This is not a general performance estimate. |
| Deployment checks | Both Docker Compose configurations validated. The full Streamlit app started and returned a successful health check. Docker images were not built here; GitHub CI is configured to build and smoke-test both. No remote repository or hosted deployment was created. |

The benchmark captures mistakes rather than smoothing them away. The same local model, when used as a critic, is not independent scientific verification. Always inspect cited sources and keep clinical and confidential records out of the tool.
