"""
Reproduces the project's results (see README.md). Every step is a module of src/ntf that also runs on its own.

    python main.py data switch surf      build data/isp/<network>_* from the downloaded SWITCH / SURF files
    python main.py forecast list         the forecasting study's jobs: id, name, command
    python main.py forecast train ID     run one job (train, validate, test); a finished job is skipped
    python main.py forecast score ID     score the saved model of a finished (or downloaded) job again
    python main.py rl list | train ID | score ID       the SWITCH link-sleep sweep
    python main.py hypnos list | train ID              Hypnos with perfect lookahead and with forecasts
    python main.py results               every table (RESULTS.md) and figure, from the saved results

`ids` (e.g. python main.py rl ids) prints a part's job ids, one per line, in the order scripts/slurm runs them.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))  # also without `pip install -e .`

from ntf import jobs


def run(part: str, job: jobs.Job, score: bool, force: bool) -> int:
    """Runs a job as `python -m module args` from the repo folder, its output also written to logs/<part>/."""
    if not score and (ROOT / job.done).exists() and not force:
        print(f"{job.name}: finished already ({job.done}); --force runs it again")
        return 0
    log = ROOT / "logs" / part / f"{job.id}-{job.name}{'-score' if score else ''}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u"] + job.command(score)[1:]
    print(f"{job.name}: {' '.join(job.command(score))}  (log: {log.relative_to(ROOT)})", flush=True)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH")])))
    with open(log, "w") as handle:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True)
        for line in process.stdout:
            sys.stdout.write(line)
            handle.write(line)
        return process.wait()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="part", required=True)
    data = sub.add_parser("data", help="build data/isp/<network>_* (scripts/prepare_data.sh runs it)")
    data.add_argument("networks", nargs="*", choices=["switch", "surf"], default=["switch", "surf"])
    for part in jobs.PARTS:
        q = sub.add_parser(part)
        q.add_argument("command", choices=["list", "ids", "train", "score"])
        q.add_argument("id", nargs="?", type=int)
        q.add_argument("--force", action="store_true", help="train: run a finished job again")
    sub.add_parser("results", help="every table and figure, from the saved results")
    a = p.parse_args()

    if a.part == "data":
        from ntf.data.isp import build
        for name in a.networks:
            build(name, str(ROOT / "data" / "isp"))
        return 0
    if a.part == "results":
        from ntf import results
        results.main()
        return 0
    if a.command == "list":
        for job in jobs.PARTS[a.part]():
            state = "done" if (ROOT / job.done).exists() else "    "
            print(f"{job.id:5d} {state} {job.name:45s} {' '.join(job.command())}")
        return 0
    if a.command == "ids":
        print("\n".join(str(job.id) for job in jobs.PARTS[a.part]()))
        return 0
    if a.id is None:
        p.error(f"{a.part} {a.command} needs a job id (python main.py {a.part} list)")
    job = jobs.find(a.part, a.id)
    if a.command == "score" and job.score is None:
        p.error(f"{job.name} has no saved model to score; train runs it")
    return run(a.part, job, a.command == "score", a.force)


if __name__ == "__main__":
    sys.exit(main())
