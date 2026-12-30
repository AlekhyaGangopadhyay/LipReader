"""Finish the existing benchmark report once the local archive has arrived."""
from pathlib import Path
import subprocess
import sys
import time

here = Path(__file__).resolve().parent
folder = here / "m15b_benchmark" / "output"
for attempt in range(90):
    if (folder / "predictions.csv").is_file() and (folder / "07_paired_changes.png").is_file():
        subprocess.run([sys.executable, "-S", "-X", "utf8", str(here / "report_m15b.py"),
                        "m15b_study", "m15b_benchmark"], check=True)
        break
    time.sleep(60)
