"""Entrypoint. Restrict smoke/limited evaluation to a separate output directory."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
STAGES = [
    "download",
    "analyze",
    "quality",
    "experiments",
    "robustness",
    "train",
    "predict",
    "evaluate",
    "report",
]


def call(module, *args):
    subprocess.run([sys.executable, "-m", "scripts." + module, *map(str, args)], check=True)


def smoke(limit, device):
    from scripts.run_experiments import samples, run, measure
    import pandas as pd
    from src.core import P, cache_path

    outputs = []
    for name in ["Peter", "YAT"]:
        df = samples(name, limit=limit)
        run(df, P["methods"], device)
        paths = [cache_path(i, m) for i in df.index for m in P["methods"]]
        before = [p.stat().st_mtime_ns for p in paths]
        run(df, P["methods"], device)
        assert [p.stat().st_mtime_ns for p in paths] == before
        outputs.extend(measure(df, P["methods"]))
    out = pd.DataFrame(outputs)
    assert out.f1_50.between(0, 1).all()
    out.to_csv("data/cache/smoke.csv", index=False)
    print(out.groupby(["dataset", "split"]).size())


def overview():
    import pandas as pd

    table = pd.read_csv("results/datasets_overview.csv")
    counts = pd.concat(
        [pd.read_csv(f"results/{s}_image_quality.csv") for s in ["external", "yat19"]]
    ).dataset.value_counts()
    table["analyzed"] = table.dataset.map(counts).fillna(0).astype(int)
    table.to_csv("results/datasets_overview.csv", index=False, encoding="utf-8-sig")


def main():
    os.chdir(ROOT)
    os.environ["PYTHONUTF8"] = "1"
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["all", *STAGES], default="all")
    p.add_argument("--device", choices=["auto", "cpu", "dml"], default="auto")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    if args.limit is not None and args.limit < 1:
        p.error("--limit > 0")
    debug = args.smoke_test or args.limit is not None
    stages = STAGES.copy() if args.stage == "all" else [args.stage]
    if debug and args.stage == "all":
        stages = ["download", "analyze", "experiments"]
    if debug and set(stages) - {"download", "analyze", "quality", "experiments"}:
        p.error("Для отладки используйте --stage experiments или --stage all")
    Path("results").mkdir(exist_ok=True)
    call("check_environment")
    device = ["--device", args.device]
    analyzed = False
    for stage in stages:
        start = time.perf_counter()
        print(stage, flush=True)
        if stage == "download":
            call("download_external")
            call("download")
            from src.core import weights

            weights()
        elif stage in ("analyze", "quality"):
            if analyzed:
                continue
            if not (
                args.resume
                and all(
                    Path(f"results/{s}_image_quality.csv").exists()
                    and Path(f"results/{s}_image_quality.csv").stat().st_mtime
                    > Path(f"data/manifests/{name}.csv").stat().st_mtime
                    for s, name in [("yat19", "yat19"), ("external", "external_datasets")]
                )
            ):
                call("analyze_datasets")
            overview()
            analyzed = True
        elif stage == "experiments":
            if debug:
                smoke(args.limit or 2, args.device)
            else:
                call("run_experiments", *device)
        elif stage == "robustness":
            call("robustness_test", *device)
        elif stage == "train":
            call("train")
            call("selector_diagnostics")
        elif stage == "predict":
            call("predict", *device)
        elif stage == "evaluate":
            call("evaluate")
            call("visualize")
            call("analyze_errors")
            call("summarize")
        elif stage == "report":
            call("generate_report")
            call("defense")
        with open("data/cache/timing.jsonl", "a", encoding="utf8") as f:
            f.write(
                json.dumps(dict(stage=stage, debug=debug, seconds=time.perf_counter() - start)) + "\n"
            )


if __name__ == "__main__":
    main()
