"""Upload this repository's experiment records to Weights & Biases.

One W&B run per trained model: its settings, the training loss curve (parsed from the local
training logs when they are present), dev NDCG@10 per epoch, and the test metrics and stage
timings from ``results/``. One more run holds the summary tables. Runs are matched by name,
so running the script again replaces them instead of duplicating.

    uv run --group tracking python scripts/log_to_wandb.py --entity <account or team> --project energy-distance-gpu
"""

import argparse
import json
import re
from pathlib import Path

import wandb

from edgpu.data import ROOT

parser = argparse.ArgumentParser()
parser.add_argument("--entity", required=True, help="W&B account or team that owns the project")
parser.add_argument("--project", default="energy-distance-gpu")
args = parser.parse_args()

RESULTS = ROOT / "results"
STEP = re.compile(r"^epoch (\d+) step (\d+)/\d+ loss ([\d.]+) lr ([\d.e+-]+) ([\d.]+) steps/s")
SETTINGS = wandb.Settings(console="off", x_disable_stats=True)
api = wandb.Api(timeout=60)


def training_curves() -> dict[str, list[tuple]]:
    """{model name: [(epoch, step, loss, lr, steps_per_s), ...]} from runs/logs/*.log."""
    curves, current = {}, None
    for log in sorted((ROOT / "runs" / "logs").glob("*.log")):
        for line in log.read_text(errors="replace").splitlines():
            if line.startswith('{"sim"'):
                current = curves.setdefault(Path(json.loads(line)["out"]).name, [])
            elif current is not None and (m := STEP.match(line)):
                current.append((int(m[1]), int(m[2]), float(m[3]), float(m[4]), float(m[5])))
    return curves


def evaluation(name: str, sim: str, subset: str) -> dict | None:
    hits = list((RESULTS / subset).glob(f"{name}-[0-9]*/{sim}_cuda.json"))
    return json.loads(hits[0].read_text()) if hits else None


def start(name: str, **kwargs):
    """New run called ``name``, replacing any earlier upload with that name.

    W&B never lets a deleted run's id be used again, so runs are matched by display name
    and each upload gets a fresh id.
    """
    try:
        for old in api.runs(f"{args.entity}/{args.project}", filters={"display_name": name}):
            old.delete()
    except (ValueError, wandb.errors.CommError):
        pass  # the project does not exist yet
    return wandb.init(entity=args.entity, project=args.project, name=name, settings=SETTINGS, **kwargs)


curves = training_curves()
results_rows = []
for path in sorted((RESULTS / "training").glob("*.json")):
    name, record = path.stem, json.loads(path.read_text())
    cfg, sim = record["config"], record["config"]["sim"]
    evals = {s: evaluation(name, sim, s) for s in ("report50k", "full")}
    gpus = next((e["env"]["gpus"] for e in evals.values() if e), [])
    index = int(cfg["device"].split(":")[1]) if ":" in cfg["device"] else 0
    config = {k: cfg[k] for k in ("sim", "scale", "lr", "epochs", "batch_size", "max_seq_len", "seed", "base",
                                  "pairs", "steps_per_epoch")}
    config.update(train_gpu=gpus[index] if index < len(gpus) else cfg["device"], dtype="float16 autocast, float32 distances",
                  eval_dtype="float32", eval_batch=128, top_k=1000)
    run = start(name, config=config, job_type="train-and-evaluate",
                group=f"{sim}-scale{int(cfg['scale'])}-L{cfg['max_seq_len']}",
                tags=[sim, f"L{cfg['max_seq_len']}", f"seed{cfg['seed']}", f"scale{int(cfg['scale'])}"])

    per_epoch = cfg["steps_per_epoch"]
    points = {}
    for epoch, step, loss, lr, rate in curves.get(name, []):
        points[(epoch - 1) * per_epoch + step] = {"train/loss": loss, "train/lr": lr, "train/steps_per_s": rate,
                                                  "epoch": epoch - 1 + step / per_epoch}
    for h in record["history"]:
        points.setdefault(h["epoch"] * per_epoch, {"epoch": h["epoch"]}).update(
            {"dev/ndcg@10": h["dev_ndcg@10"], "train/epoch_seconds": h["epoch_seconds"]})
    # Test metrics and stage timings go on the last point, so they show up as charts and as
    # run-table columns without relying on the summary alone.
    final = points.setdefault(cfg["epochs"] * per_epoch, {})
    final["dev/best_ndcg@10"] = record["best"]
    for subset, e in evals.items():
        if e is None:
            continue
        for k in ("ndcg@1", "ndcg@5", "ndcg@10", "recall@100"):
            final[f"{subset}/{k}"] = e["metrics"][k]
        for k, v in e["seconds"].items():
            if v is not None:
                final[f"{subset}/seconds/{k}"] = v
        results_rows.append([name, sim, cfg["scale"], cfg["max_seq_len"], cfg["seed"], subset, e["n_docs"],
                             *(e["metrics"][k] for k in ("ndcg@1", "ndcg@5", "ndcg@10", "recall@100"))])
    for step in sorted(points):
        run.log(points[step], step=step)
    run.finish()
    print(f"uploaded {name}: {len(points)} points, test sets {[s for s, e in evals.items() if e]}", flush=True)

# Summary tables: accuracy, stage timings, the split by query length, and the CPU-vs-GPU check.
run = start("summary-tables", job_type="tables", group="tables")
run.log({"accuracy": wandb.Table(
    columns=["model", "sim", "loss scale", "token limit", "seed", "test set", "passages", "ndcg@1", "ndcg@5", "ndcg@10",
             "recall@100"], data=results_rows)})

bench = []
for path in sorted((RESULTS / "benchmark").glob("*.json")):
    for r in json.loads(path.read_text())["rows"]:
        bench.append([path.stem.rsplit("-", 1)[0], r["subset"], r["device"], r["method"], r["n_queries"], r["n_docs"],
                      r["encode_queries_s"], r["encode_docs_s"], r.get("prepare_s"), r["score_s"], r.get("peak_gib"),
                      r["repeats"], r["ndcg@10"]])
run.log({"stage_timings": wandb.Table(
    columns=["model", "test set", "device", "method", "queries", "passages", "encode queries (s)", "encode passages (s)",
             "prepare (s)", "score + top-k (s), median", "peak GPU GiB", "repeats", "ndcg@10"], data=bench)})

lengths = []
for path in sorted((RESULTS / "full").glob("by_query_length__*.json")):
    for r in json.loads(path.read_text())["rows"]:
        lengths.append([path.stem.split("__", 1)[1], r["queries"], r["n"], r["ed"], r["cos"], r["diff"], *r["ci95"]])
run.log({"by_query_length_full_corpus": wandb.Table(
    columns=["comparison", "queries", "n", "ED ndcg@10", "cosine ndcg@10", "ED - cosine", "95% low", "95% high"],
    data=lengths)})

checks = []
for path in sorted((RESULTS / "equivalence").glob("*.json")):
    report = json.loads(path.read_text())
    for sim, s in report["sims"].items():
        for p, c in s["vs_reference"].items():
            checks.append([report["subset"], Path(report["model"]).name, sim, p, s["metrics"][p]["ndcg@10"],
                           c["max_abs_score_diff"], c["top10_identical"], c["queries"], c["top10_real_mismatches"]])
run.log({"cpu_vs_gpu": wandb.Table(
    columns=["test set", "model", "sim", "path", "ndcg@10", "max abs score diff vs float64", "top-10 identical",
             "queries checked", "real mismatches"], data=checks)})
print(f"dashboard: {run.project_url}")
run.finish()
