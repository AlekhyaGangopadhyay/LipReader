"""Bundle reproducibility inputs and diagnostic outputs. No weights, raw videos or API credentials."""
from pathlib import Path
import zipfile, hashlib, json
root=Path(__file__).resolve().parent
home=root.parent
docs=["M20_GRID_Kaggle.ipynb","M17_GRID_Kaggle.ipynb","M18_GRID_Kaggle.ipynb","M19_GRID_Kaggle.ipynb",
      "GRID_research_findings.pdf","GRID_research_findings.html"]
files=[home/n for n in docs]
scripts=["overall_m20","audit_m20_repeat","audit_m20","m20_intervals","audit_m15b","audit_m16","audit_m17","audit_m18","audit_m19","context_design","context_effect",
         "m19_intervals","report_m19","print_m19","m18_letter_diagnostic","package_m19"]
files.extend(root/(n+".py") for n in scripts)
for run in ["m15b_study","m15b_benchmark","m17_study","m17_benchmark","m18_pilot","m19_validation","m20_validation","m20_repeat"]:
    base=root/run
    for p in base.glob("*.ipynb"):files.append(p)
    for name in ["kernel-metadata.json","submitted.json"]:
        if (base/name).is_file():files.append(base/name)
    for p in (base/"output").rglob("*"):
        if p.suffix not in (".json",".md",".csv",".png",".tex"):continue
        if p.name.startswith("01_crop") or p.name.endswith("_pred.csv"):continue
        if p.name=="checksums.json":continue
        if run.startswith("m15") and p.name not in ["enrollment.csv","predictions.csv","config.json","protocol.json"]:continue
        files.append(p)
readme="""# GRID experiment files

Start with GRID_research_findings.pdf. The HTML version contains the same text and vector charts.
The four standalone notebooks are archived for inspection. The submitted versions are under kaggle_runs.
M20 GRID Validation is the consolidated notebook for 15 comparisons. By default it reuses the ten prior M19 results. REBUILD_PREVIOUS=True reruns the earlier methods from their original inputs. The Kaggle inputs are listed in its kernel-metadata.json.
The original datasets, private notebook outputs and trained weights are external dependencies for training.
No original lip images, recordings, checkpoint binaries or Kaggle credentials are included in this archive.

## Recompute the analysis
Run from the extracted project root with Python 3 and NumPy. No Kaggle access is required for these checks.

    python kaggle_runs/audit_m17.py m17_study
    python kaggle_runs/audit_m17.py m17_benchmark
    python kaggle_runs/audit_m18.py m18_pilot
    python kaggle_runs/m18_letter_diagnostic.py
    python kaggle_runs/context_effect.py
    python kaggle_runs/audit_m19.py
    python kaggle_runs/m19_intervals.py
    python kaggle_runs/audit_m20.py
    python kaggle_runs/m20_intervals.py
    python kaggle_runs/audit_m20_repeat.py
    python kaggle_runs/overall_m20.py
    python kaggle_runs/report_m19.py

The optional PDF rendering helper uses Chrome, pypdf and Windows. Elsewhere, print the HTML to A4 with no margins and background colors enabled.
The audit reads submitted notebook hashes, enrollment and prediction records. It does not retrain the models.

## How to read the tables
- Each run folder contains its own output directory. M19 audited_results.csv separates the 240 earlier pilot clips, the remaining 1259, and the complete validation set. family_intervals.csv contains the simultaneous sensitivity analysis.
- The M17 protocols use 5 draws. M19 and M20 validation use the first 2. Compare methods within a single run on the same clips and draws.
- The four-speaker benchmark is a repeat evaluation. All M19 scores are validation results. M20 GRID Repeat uses the frozen validation settings on the four-speaker repeat benchmark with five draws. Set BENCHMARK=True in the root M20 notebook for this profile. WER and sentence accuracy are percentages.
- The coverage scheduler has access to prompt identities for the eligible enrollment pool. Each fit sees 100 labeled enrollment recordings per speaker per draw. The binary specialists use the 50 relevant clips and additional training-speaker examples.
- The research draft is for project use. Check corpus terms before sharing any data or derived identifiers publicly.
"""
with zipfile.ZipFile(home/"GRID_research_materials.zip","w",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    manifest={}
    for file in files:
        key=file.relative_to(home).as_posix()
        if key in manifest:continue
        data=file.read_bytes()
        manifest[key]=hashlib.sha256(data).hexdigest()
        z.writestr(key,data)
    z.writestr("README.md",readme)
    z.writestr("SHA256.json",json.dumps(manifest,indent=2))
with zipfile.ZipFile(home/"GRID_research_materials.zip") as z:
    assert z.testzip() is None and len(z.namelist())==len(manifest)+2
    print(len(z.namelist()),"files verified")
