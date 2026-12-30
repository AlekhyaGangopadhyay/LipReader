import tempfile,zipfile,subprocess,sys,hashlib,json
from pathlib import Path
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as dest:
    with zipfile.ZipFile("GRID_research_materials.zip") as z:
        for k,h in json.loads(z.read("SHA256.json")).items():assert hashlib.sha256(z.read(k)).hexdigest()==h
        z.extractall(dest)
    base=Path(dest)
    for line in (base/'README.md').read_text(encoding='utf8').splitlines():
        if not line.strip().startswith("python "):continue
        args=line.split()[1:]
        r=subprocess.run([sys.executable,'-X','utf8',*args],cwd=dest,capture_output=True,text=True,encoding="utf-8")
        print(args[0],r.returncode,flush=True)
        if r.returncode:
            print(r.stderr[-650:]);break
    else:print("Reproduced HTML matches:",(base/'GRID_research_findings.html').read_bytes()==Path('GRID_research_findings.html').read_bytes())
