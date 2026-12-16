"""Validate all PDF pages, preserve original figures and export the R2 paper bundle."""
from __future__ import annotations

import hashlib
import json
import shutil
import zipfile

import pandas as pd
from pypdf import PdfReader

from cf_mimo.evaluation.final_r2 import OUT, ROOT
from cf_mimo.paths import PROJECT_ROOT
from report_final_r2 import make

PLOTS = PROJECT_ROOT / "plots"
FIGS = {
    3: ("compare_wsr", 4.8, 3.55),
    4: ("pareto_wsr_latency_K30_v14_cpu20", 4.8, 3.55),
    8: ("channel_generalization_percent", 9.2, 2.85),
    5: ("per_user_rate_cdf_K10", 4.6, 3.3),
    6: ("convergence_v2_K30", 4.6, 3.3),
    7: ("diff_user_compare", 4.6, 3.3),
    9: ("robustness_combined_abs", 8.6, 3.15),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_pdf(path, w, h):
    reader = PdfReader(path)
    assert len(reader.pages) == 1
    pg = reader.pages[0]
    assert abs(float(pg.mediabox.width) - w*72) < .01 and abs(float(pg.mediabox.height) - h*72) < .01
    assert len(pg.images) == 0 and len(pg.extract_text()) > 50
    fonts = set()
    for ref in pg["/Resources"]["/Font"].get_object().values():
        ft = ref.get_object()
        assert ft["/Subtype"] == "/Type0"
        desc = ft["/DescendantFonts"][0].get_object()["/FontDescriptor"].get_object()
        assert "/FontFile2" in desc
        name = ft["/BaseFont"].split("+")[-1]
        assert name.startswith(("TimesNewRoman", "STIX")), name
        fonts.add(name)
    assert any(n.startswith("TimesNewRoman") for n in fonts)
    return dict(width_in=w, height_in=h, pages=len(reader.pages), images=len(pg.images),
                fonts=" / ".join(sorted(fonts)), embedded_truetype=True, sha256=sha(path))


def package(path, files):
    mapped = {f.relative_to(PROJECT_ROOT).as_posix(): f for f in files}
    hashes = {name: sha(f) for name, f in sorted(mapped.items())}
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name in hashes:
            z.write(mapped[name], name)
        z.writestr("SHA256SUMS", "".join(f"{digest}  {name}\n" for name, digest in hashes.items()))
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        for name, digest in hashes.items():
            assert hashlib.sha256(z.read(name)).hexdigest() == digest
    print(path.name, len(hashes), "files plus SHA256SUMS")


def export():
    historical = json.loads((OUT / "history/history_sources.json").read_text(encoding="utf-8"))["figures"]
    before = OUT / "before"
    before.mkdir(exist_ok=True)
    records, publish = [], {}
    for number, (stem, width, height) in FIGS.items():
        folder = OUT / ("history" if stem in historical else "figures")
        pdf = folder / (stem+".pdf")
        rec = check_pdf(pdf, width, height)
        if stem in historical:
            prior = PROJECT_ROOT / historical[stem]["paper_pdf"]["path"]
        elif number == 8:
            prior = PLOTS / "results/baseline_v3" / pdf.name
        else:
            prior = before / pdf.name
            if not prior.exists():
                prior = PLOTS / pdf.name
        if prior.exists() and prior != before / pdf.name and not (before / pdf.name).exists():
            shutil.copy2(prior, before / pdf.name)
        for ext in (".pdf", ".png"):
            dest = PLOTS / (stem+ext)
            assert (folder / dest.name).is_file()
            if dest.exists() and not (before / dest.name).exists() and sha(dest) != sha(folder / dest.name):
                shutil.copy2(dest, before / dest.name)
            publish[dest] = folder / dest.name
        records.append(dict(figure=number, output=str((PLOTS/pdf.name).relative_to(PROJECT_ROOT)),
                            before=str((before/pdf.name).relative_to(PROJECT_ROOT)) if (before/pdf.name).exists() else "",
                            before_sha256=sha(before/pdf.name) if (before/pdf.name).exists() else "", **rec))
    check_pdf(OUT / "figures/validation_depth_K30.pdf", 8.6, 3.15)
    pd.DataFrame(records).sort_values("figure").to_csv(OUT / "figure_audit.csv", index=False)
    make()
    for dest, source in publish.items():
        shutil.copy2(source, dest)
        assert sha(dest) == sha(source)
    package(OUT / "tcom_final_r2_figures.zip", [f for f in publish if f.suffix == ".pdf"])
    data = [f for f in OUT.rglob("*") if f.is_file() and f.suffix in (".csv", ".json")
            and "history_preview" not in f.parts]
    data += [f for f in ROOT.rglob("*") if f.is_file() and f.suffix in (".csv", ".json")]
    package(OUT / "tcom_final_r2_csv.zip", data)
    print("R2 export verified.")


if __name__ == "__main__":
    export()
