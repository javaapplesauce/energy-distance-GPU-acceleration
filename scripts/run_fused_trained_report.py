"""Continue trained report50k validation, then benchmark only after its gate passes.

Run after the memory-mapped GPU embedding cache has been prepared. Results and
phase status are saved incrementally. A timeout/failure leaves timing provisional.
"""
import argparse
import datetime
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/edcloud-lr2e-05-s100")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--validation-timeout", type=int, default=3600,
                        help="maximum seconds for the full CPU/FP64 gate; timeout never counts as a pass")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "study_status.json"
    if state_path.exists():
        parser.error("study_status.json already exists; use a new output directory")
    state = {"model": args.model, "subset": "report50k", "status": "running", "phases": []}
    def save():
        state_path.write_text(json.dumps(state, indent=2) + "\n")
    def run(name, argv, timeout=None):
        phase = {"name": name, "command": [sys.executable, *argv],
                 "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "status": "running"}
        state["phases"].append(phase)
        save()
        print("START:", name, flush=True)
        try:
            with (out / (name + ".log")).open("w") as log:
                process = subprocess.run(phase["command"], cwd=root, stdout=log,
                                         stderr=subprocess.STDOUT, timeout=timeout)
            phase["returncode"] = process.returncode
            phase["status"] = "passed" if process.returncode == 0 else "failed"
        except subprocess.TimeoutExpired:
            phase["status"] = "timeout"
            phase["timeout_seconds"] = timeout
        phase["ended_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        save()
        print("END:", name, phase["status"], flush=True)
        if phase["status"] != "passed":
            state["status"] = "incomplete: " + name + " " + phase["status"]
            save()
            raise SystemExit(1)
    save()
    for backend in ("torch", "numba"):
        run("quality_" + backend,
            ["scripts/evaluate.py", "--subset", "report50k", "--model", args.model,
             "--sim", "ed-cloud", "--device", args.device, "--cloud-backend", backend,
             "--mmap-doc-clouds", "--out-root", str(out / "quality" / backend)])
    run("cpu_fp64_equivalence",
        ["scripts/check_equivalence.py", "--subset", "report50k", "--sims", "ed-cloud",
         "--cloud-backend", "numba", "--model", args.model, "--gpu", args.device,
         "--skip-cpu-encode", "--mmap-doc-clouds"], timeout=args.validation_timeout)
    state["report50k_equivalence_passed"] = True
    save()
    run("balanced_timing",
        ["scripts/benchmark_fused_balanced.py", "--model", args.model, "--subset", "report50k",
         "--device", args.device, "--mmap-doc-clouds", "--out", str(out / "balanced.json")])
    state["status"] = "complete"
    save()
    print("TRAINED_REPORT50K_STUDY_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
