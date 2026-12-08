"""Run the fixed matrix as independent deterministic processes."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ("mobile", "resnet", "background", "consistency", "proposed")
SEEDS = (42, 102, 202)


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    cli.add_argument("--resume", action="store_true", help="Skip completed run logs for the unchanged protocol")
    args = cli.parse_args()
    for experiment in EXPERIMENTS:
        for seed in SEEDS:
            if args.resume and (ROOT / "results" / "metrics" / f"{experiment}-{seed}.json").exists() and (
                    ROOT / "results" / "checkpoints" / f"{experiment}-{seed}.pt").exists():
                continue
            for module in ("src.train", "src.evaluate"):
                subprocess.run([sys.executable, "-m", module, "--experiment", experiment, "--seed", str(seed),
                                "--device", args.device], cwd=ROOT, check=True,
                               env=os.environ | {"PYTHONHASHSEED": str(seed)})


if __name__ == "__main__":
    main()
