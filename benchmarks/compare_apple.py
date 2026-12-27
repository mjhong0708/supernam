"""Run compiled A2 training in isolated processes, reversing the order on alternate pairs.

caffeinate -i uv run python benchmarks/compare_apple.py --output a2-results.json
"""

import argparse
import hashlib
import json
import math
import platform
import re
import subprocess
import sys
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from statistics import median

from mlx_a2 import data, mlx_step, torch_step


def worker(name, args):
    dataset = data(16, 8192)
    weights, x, y = dataset
    assert x.shape == (16, 14538, 1) and y.shape == (16, 8192, 1)
    digest = hashlib.sha256()
    for array in [a for layer in weights for a in layer] + [x, y]:
        digest.update(array)
    run = torch_step(dataset, True) if name == "torch" else mlx_step(dataset, True, True)
    other = "mlx.core" if name == "torch" else "torch"
    if other in sys.modules:
        raise RuntimeError(f"Unexpected {other} import in {name} process")

    def measure(n):
        start = time.monotonic()
        loss = run(n)
        end = time.monotonic()
        if not math.isfinite(loss):
            raise ValueError("Non-finite loss")
        return {"ms": (end - start) * 1000 / n, "loss": loss, "start": start, "end": end}

    first = measure(1)
    warmup = [measure(args.steps) for _ in range(args.warmup_groups)]
    groups = [measure(args.steps) for _ in range(args.groups)]
    print(
        json.dumps(
            {
                "model": name,
                "sha256": digest.hexdigest(),
                "first": first,
                "warmup": warmup,
                "groups": groups,
                "median_ms": median(g["ms"] for g in groups),
            }
        )
    )


def read(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def sample():
    stats = read("ioreg", "-r", "-c", "AGXAccelerator", "-d", "1")
    util = re.search(r'"Device Utilization %"=(\d+)', stats)
    return {
        "at": time.monotonic(),
        "gpu_pct": int(util[1]) if util else None,
        "pressure": int(read("sysctl", "-n", "kern.memorystatus_vm_pressure_level")),
    }


def trial(name, args):
    idle = []
    for _ in range(3):
        time.sleep(1)
        idle.append(sample())
    print(f"{name} baseline GPU % {[s['gpu_pct'] for s in idle]}", flush=True)
    monitor = []
    cmd = [
        sys.executable,
        __file__,
        "--worker",
        name,
        "--steps",
        str(args.steps),
        "--warmup-groups",
        str(args.warmup_groups),
        "--groups",
        str(args.groups),
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
        while True:
            monitor.append(sample())
            try:
                stdout, _ = proc.communicate(timeout=1)
                break
            except subprocess.TimeoutExpired:
                continue
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, cmd)
        result = json.loads(stdout)
    result.update(
        idle=idle,
        monitor=monitor,
        power=read("pmset", "-g", "batt").splitlines()[0],
        thermal=read("pmset", "-g", "therm"),
    )
    times = [round(g["ms"], 2) for g in result["groups"]]
    print(
        f"{name} median {result['median_ms']:.2f} ms, groups {times}, final loss {result['groups'][-1]['loss']:.7f}",
        flush=True,
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs", type=int, default=2)
    p.add_argument("--groups", type=int, default=10)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--warmup-groups", type=int, default=7)
    p.add_argument("--output", type=Path, default=Path("a2-results.json"))
    p.add_argument("--worker", choices=["torch", "metal"], help=argparse.SUPPRESS)
    args = p.parse_args()
    if min(args.pairs, args.groups, args.steps, args.warmup_groups) < 1:
        p.error("Counts must be positive")
    if args.worker:
        worker(args.worker, args)
        return
    if args.output.exists():
        p.error(f"{args.output} already exists. Choose a new --output")
    runs = []
    report = {
        "started": datetime.now().astimezone().isoformat(),
        "chip": read("sysctl", "-n", "machdep.cpu.brand_string"),
        "macOS": platform.mac_ver()[0],
        "python": platform.python_version(),
        "versions": {pkg: version(pkg) for pkg in ("torch", "mlx", "numpy")},
        "args": vars(args),
        "seed": 83,
        "batch": 16,
        "input_samples": 14538,
        "output_samples": 8192,
        "runs": runs,
    }
    for pair in range(args.pairs):
        for name in ("torch", "metal") if pair % 2 == 0 else ("metal", "torch"):
            r = trial(name, args)
            runs.append(r)
            args.output.write_text(json.dumps(report, default=str, indent=2) + "\n")
            if r["sha256"] != runs[0]["sha256"] or not math.isclose(
                r["first"]["loss"], runs[0]["first"]["loss"], rel_tol=1e-5
            ):
                raise ValueError("Data or initial loss mismatch")
    for name in ("torch", "metal"):
        values = [g["ms"] for r in runs if r["model"] == name for g in r["groups"]]
        print(f"{name} pooled median {median(values):.2f} ms, mean {sum(values) / len(values):.2f} ms")


if __name__ == "__main__":
    main()
