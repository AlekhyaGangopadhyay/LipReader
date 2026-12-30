from pathlib import Path
from tempfile import TemporaryDirectory
from subprocess import run, CREATE_NO_WINDOW
import pypdf, re
home=Path(__file__).resolve().parent.parent
file=home/"GRID_research_findings.html"
with TemporaryDirectory(ignore_cleanup_errors=True) as folder:
    target=Path(folder)/"findings.pdf"
    result=run([r"C:\Program Files\Google\Chrome\Application\chrome.exe","--headless","--disable-extensions","--disable-gpu","--no-first-run","--no-pdf-header-footer","--disable-background-networking","--user-data-dir="+folder,"--print-to-pdf="+str(target),file.as_uri()],capture_output=True,creationflags=CREATE_NO_WINDOW,timeout=60)
    if not target.is_file():raise ValueError(result.stderr[-500:])
    pages=pypdf.PdfReader(target).pages
    for i,p in enumerate(pages):
        text=p.extract_text()
        print(i+1,len(text),text[:55],text[-65:])
    assert len(pages)==file.read_text(encoding='utf8').count("<section>")
    (home/"GRID_research_findings.pdf").write_bytes(target.read_bytes())
