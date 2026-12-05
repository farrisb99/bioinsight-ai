"""Local-only MLflow tracking; never logs raw samples, prompts, or identifiers."""
from pathlib import Path
import math
import os

from bioinsight.paths import data_root
EXPERIMENT = "BioInsight AI"


def client(root=None):
    os.environ.setdefault("MLFLOW_ENABLE_TELEMETRY", "false")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException
    path = Path(root or data_root() / "tracking").resolve()
    path.mkdir(parents=True, exist_ok=True)
    c = MlflowClient(tracking_uri="sqlite:///" + str(path / "mlflow.db"))
    e = c.get_experiment_by_name(EXPERIMENT)
    if e is None:
        try:
            eid = c.create_experiment(EXPERIMENT, artifact_location=(path / "artifacts").as_uri())
        except MlflowException:
            e = c.get_experiment_by_name(EXPERIMENT)
            if e is None:
                raise
            eid = e.experiment_id
    else:
        eid = e.experiment_id
    return c, eid


def log(kind, metrics, params, root=None):
    c, eid = client(root)
    r = c.create_run(eid, tags={"run_kind": kind}, run_name=kind)
    rid = r.info.run_id
    try:
        for k, v in params.items():
            c.log_param(rid, k, str(v))
        for k, v in metrics.items():
            if math.isfinite(float(v)):
                c.log_metric(rid, k, float(v))
    except Exception:
        c.set_terminated(rid, "FAILED")
        raise
    c.set_terminated(rid, "FINISHED")
    return rid


def history(root=None):
    c, eid = client(root)
    return [{"run_id": r.info.run_id, "kind": r.data.tags.get("run_kind"), "status": r.info.status,
             "params": r.data.params, "metrics": r.data.metrics}
            for r in c.search_runs([eid], max_results=50, order_by=["attributes.start_time DESC"])]
