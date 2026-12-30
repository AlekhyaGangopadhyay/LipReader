"""Watch private GRID runs and download only the report archives and logs."""
from pathlib import Path
from datetime import datetime
import argparse
import hashlib
import json
import subprocess
import time
import zipfile


ROOT = Path(__file__).resolve().parent


def cli(*args, timeout=90):
    result = subprocess.run([r"D:\anaconda3\Scripts\kaggle.exe", "kernels", *args],
                            capture_output=True, text=True, encoding="utf-8", errors="replace",
                            timeout=timeout)
    if result.returncode:
        raise RuntimeError(result.stdout[-400:] + result.stderr[-400:])
    return result.stdout


def check_run(folder):
    path = ROOT / folder
    cfg = json.loads((path / "kernel-metadata.json").read_text())
    slug = cfg["id"]
    state = cli("status", slug).strip()
    now = datetime.now().isoformat(timespec="seconds")
    print(now, state, flush=True)
    with (path / "progress.txt").open("a", encoding="utf-8") as stream:
        print(now, state, file=stream)
    if "COMPLETE" not in state and "ERROR" not in state and "CANCEL" not in state:
        return False
    output = path / "output"
    output.mkdir(exist_ok=True)
    logs = cli("logs", slug)
    (output / "execution.log").write_text(logs, encoding="utf-8")
    if "COMPLETE" not in state:
        print(logs[-1200:], flush=True)
        return True
    cli("output", slug, "-p", str(output), "--page-size", "200", "--file-pattern",
        r".*\.zip$", "--quiet", timeout=600)
    archives = sorted(output.glob("*.zip"), key=lambda item: item.stat().st_mtime)
    if not archives:
        raise RuntimeError("No results ZIP available")
    with zipfile.ZipFile(archives[-1]) as z:
        checks = json.loads(z.read("checksums.json"))
        for name, expected in checks.items():
            data = z.read(name)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Invalid checksum for {name}")
            if Path(name).name == name and not name.endswith(".pt"):
                (output / name).write_bytes(data)
        print("Verified", archives[-1], flush=True)
        print(z.read("macro.csv").decode(), flush=True)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", nargs="*", default=["m15_grid", "m15b_grid"])
    parser.add_argument("--interval", type=int, default=60)
    options = parser.parse_args()
    remaining = list(options.folders)
    while remaining:
        for folder in remaining.copy():
            try:
                if check_run(folder):
                    remaining.remove(folder)
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                print(folder, exc, flush=True)
        if remaining:
            time.sleep(options.interval)
