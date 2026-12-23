"""Drive Kaggle from a laptop (no local GPU): build a kernel from this repo, push it with GPU+Internet,
poll until done, and pull results. Needs `pip install kaggle` and Kaggle API credentials configured by
the user (never print or commit them). Written against the Kaggle CLI; verify flags with `kaggle kernels --help`.

  python scripts/kaggle_driver.py push   --stages data audit baselines [--slug fairaudit-run] [--dry-run]
  python scripts/kaggle_driver.py wait   [--slug fairaudit-run] [--poll 300] [--timeout 43200]
  python scripts/kaggle_driver.py pull   [--slug fairaudit-run] [--pattern 'results/.*|figures/.*'] [--out kaggle_out]
  python scripts/kaggle_driver.py log    [--slug ...]        # last log lines if available
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = Path(os.environ.get("FAIRAUDIT_BUILD", ROOT / "kaggle_build"))


def username():
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    p = Path.home() / ".kaggle" / "kaggle.json"
    if p.exists():
        return json.loads(p.read_text()).get("username")
    try:  # newer CLI versions can report the logged-in user
        r = subprocess.run(["kaggle", "config", "view"], capture_output=True, text=True)
        for line in r.stdout.splitlines():
            if "username" in line.lower():
                return line.split(":")[-1].strip()
    except Exception:
        pass
    sys.exit("Set KAGGLE_USERNAME=<your kaggle username> (the token alone does not contain it).")


def run(cmd, check=True):
    print("$", " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout + r.stderr)
    if check and r.returncode != 0:
        sys.exit(f"command failed ({r.returncode})")
    return r


def cmd_push(a):
    user = a.user or username()
    kdir = BUILD / a.slug
    kdir.mkdir(parents=True, exist_ok=True)
    nb = kdir / "runner.ipynb"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_notebooks.py"), "--kaggle-stages", str(nb), *(a.stages or []), "--config", a.config], check=True)
    meta = {"id": f"{user}/{a.slug}", "title": a.slug.replace("-", " "), "code_file": "runner.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": not a.no_gpu, "enable_internet": True,
            "dataset_sources": a.datasets, "competition_sources": [], "kernel_sources": a.kernels}
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print("kernel dir:", kdir)
    if a.dry_run:
        print(json.dumps(meta, indent=1)); return
    cmd = ["kaggle", "kernels", "push", "-p", str(kdir)]
    if a.accelerator:  # e.g. NvidiaTeslaP100, NvidiaTeslaT4
        cmd += ["--accelerator", a.accelerator]
    ref = f"{user}/{a.slug}"
    for attempt in range(3):
        r = run(cmd, check=False)
        out = (r.stdout + r.stderr).lower()
        if r.returncode == 0 and "successfully pushed" in out:
            return
        if "session count" in out or "rejected" in out:  # the CLI exits 0 on e.g. "Maximum batch GPU session count reached"
            sys.exit("push rejected by Kaggle (see message above)")
        # Network errors (SSL EOF, timeouts) can fail after the server already accepted the push; retrying then
        # starts a duplicate GPU session. Only retry if the kernel really does not exist yet.
        time.sleep(15)
        st = run(["kaggle", "kernels", "status", ref], check=False)
        if "has status" in st.stdout.lower():
            print(f"push reported a failure but {ref} exists on Kaggle; not retrying (avoids a duplicate run)")
            return
        print(f"push attempt {attempt + 1} failed and {ref} does not exist; retrying")
    sys.exit("push failed 3 times")


def cmd_status(a, quiet=False):
    r = run(["kaggle", "kernels", "status", f"{a.user or username()}/{a.slug}"], check=False)
    return r.stdout.lower()


def cmd_wait(a):
    t0 = time.time()
    while time.time() - t0 < a.timeout:
        s = cmd_status(a)
        if "complete" in s:
            print("DONE"); return
        if "error" in s or "cancel" in s or "fail" in s:
            sys.exit("kernel ended with error/cancel; run `log` and `pull` to inspect")
        time.sleep(a.poll)
    sys.exit("timeout while waiting")


def cmd_pull(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cmd = ["kaggle", "kernels", "output", f"{a.user or username()}/{a.slug}", "-p", str(out)]
    if a.pattern:
        cmd += ["--file-pattern", a.pattern]
    run(cmd)
    print("pulled into", out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="c", required=True)
    for name in ("push", "status", "wait", "pull", "log"):
        p = sub.add_parser(name)
        p.add_argument("--slug", default="fairaudit-run")
        p.add_argument("--user", default=None)
        if name == "push":
            p.add_argument("--stages", nargs="*", default=None)
            p.add_argument("--no-gpu", action="store_true")
            p.add_argument("--config", default="configs/kaggle.yaml")
            p.add_argument("--accelerator", default=None, help="Kaggle machine shape, e.g. NvidiaTeslaP100")
            p.add_argument("--dry-run", action="store_true")
            p.add_argument("--datasets", nargs="*", default=[], help="e.g. youruser/fairaudit-state to resume")
            p.add_argument("--kernels", nargs="*", default=[])
        if name == "wait":
            p.add_argument("--poll", type=int, default=300)
            p.add_argument("--timeout", type=int, default=43200)
        if name == "pull":
            p.add_argument("--pattern", default=None)
            p.add_argument("--out", default="kaggle_out")
    a = ap.parse_args()
    {"push": cmd_push, "status": cmd_status, "wait": cmd_wait, "pull": cmd_pull, "log": cmd_status}[a.c](a)


if __name__ == "__main__":
    main()
