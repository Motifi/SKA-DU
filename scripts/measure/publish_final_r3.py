"""Verify the R3 deliverables, keep R2 originals, publish the paper copies and ZIPs."""
import argparse
import hashlib
import re
import shutil
import zipfile

import pandas as pd
from pypdf import PdfReader

from cf_mimo.evaluation.final_r3 import OUT, R2, TRAIN, save, sha
from cf_mimo.paths import PROJECT_ROOT
from publish_final_r2 import FIGS, PLOTS, check_pdf, package
from report_final_r3 import make


def archive():
    before = OUT / "before"
    before.mkdir(exist_ok=True)
    r2hash = pd.read_csv(R2 / "figure_audit.csv").set_index("figure")
    for n, (stem, _, _) in sorted(FIGS.items()):
        for ext in (".pdf", ".png"):
            name = stem + ext
            old = R2 / ("history" if n in (5, 6, 7, 9) else "figures") / name
            if ext == ".pdf" and sha(old) != r2hash.loc[n, "sha256"]:
                raise ValueError(f"R2 source changed: {name}")
            if not (before / name).exists():
                shutil.copy2(old, before / name)
            assert sha(before / name) == sha(old)


def export():
    archive()
    rows = []
    publish = {}
    for n, (stem, width, height) in sorted(FIGS.items()):
        path = OUT / "figures" / f"{stem}.pdf"
        info = check_pdf(path, width, height)
        words = PdfReader(path).pages[0].extract_text()
        assert "DeepFP-CF" not in words and "MRT" not in words and "RZF" not in words
        assert "DeepFP" in words and "SKA-DU" in words
        if n != 6:
            assert "Bipartite-GAT" in words, (n, words)
        if n == 4:
            assert "AP-par." in words and "AP-seq." in words and "Large" not in words
        rows.append(dict(figure=n, filename=path.name, **info,
                         before_sha256=sha(OUT / "before" / path.name)))
        for ext in (".pdf", ".png"):
            source = path.with_suffix(ext)
            dest = PLOTS / source.name
            if dest.exists() and sha(dest) not in {sha(OUT / "before" / source.name), sha(source)}:
                raise ValueError(f"Unrecognized edit in {dest}, refusing to overwrite")
            publish[dest] = source
    save(pd.DataFrame(rows), OUT / "figure_audit.csv")
    # Keep the seven LaTeX filenames at the ZIP root.
    bundle = OUT / "tcom_final_r3_figures.zip"
    figures = {f.name: f for f in publish.values() if f.suffix == ".pdf"}
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, source in figures.items():
            z.write(source, name)
        z.writestr("SHA256SUMS", "".join(f"{sha(f)}  {name}\n" for name, f in figures.items()))
    with zipfile.ZipFile(bundle) as z:
        assert z.testzip() is None and len(figures) == 7
        for name, source in figures.items():
            assert hashlib.sha256(z.read(name)).hexdigest() == sha(source)
    data = [f for root in (OUT, TRAIN) for f in root.rglob("*")
            if f.suffix in (".csv", ".json") and "review" not in f.parts]
    package(OUT / "tcom_final_r3_csv.zip", data)
    make()
    report = PROJECT_ROOT / "experiment_final_r3_summary.md"
    body = report.read_text(encoding="utf-8")
    for url in re.findall(r"\]\(([^)]+)\)", body):
        if "://" not in url and not (PROJECT_ROOT / url).is_file():
            raise FileNotFoundError(url)
    for dest, source in publish.items():
        shutil.copy2(source, dest)
        assert sha(source) == sha(dest)
    print("Published seven verified PDF and PNG pairs, ZIP checks passed.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archive-only", action="store_true")
    if p.parse_args().archive_only:
        archive()
    else:
        export()
