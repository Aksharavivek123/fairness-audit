"""Generate single-file runner notebooks with the whole code base embedded (base64 zip), so the only
user action is: import the .ipynb into Kaggle/Colab, enable GPU + Internet, press Run All."""
import base64, io, json, os, sys, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INCLUDE = ["src", "configs", "scripts/run_stage.py", "app", "docs", "requirements.txt", "tests"]


def pack():
    # On Windows, deep checkouts exceed MAX_PATH (260): stat/open fail silently (Path.is_file() -> False)
    # unless the \\?\ extended-length prefix is used, so walk and read through that prefix.
    root = "\\\\?\\" + str(ROOT.resolve()) if os.name == "nt" else str(ROOT)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for inc in INCLUDE:
            p = os.path.join(root, *inc.split("/"))
            if os.path.isfile(p):
                z.write(p, inc)
                continue
            for d, dirs, names in os.walk(p):
                dirs[:] = [x for x in dirs if x != "__pycache__"]
                for n in names:
                    if not n.endswith(".pyc"):
                        f = os.path.join(d, n)
                        z.write(f, os.path.relpath(f, root).replace(os.sep, "/"))
    return base64.b64encode(buf.getvalue()).decode()


def cell(kind, src):
    c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(True)}
    if kind == "code":
        c.update({"outputs": [], "execution_count": None})
    return c


def build(platform, stages=None, config="configs/kaggle.yaml"):
    kag = platform == "kaggle"
    work = "/kaggle/working" if kag else "/content"
    out = "/kaggle/working/out" if kag else "/content/drive/MyDrive/Final_Project_Fairness_Auditing/out"
    cells = [cell("markdown", f"""# Fairness-audit pipeline ({platform}): run everything
**Before running:** Settings -> Accelerator: GPU (T4) · Internet: ON{' · (Colab) Runtime -> Change runtime type -> T4 GPU' if not kag else ''}.
Then **Run All**. Each stage saves results and is skipped on re-run, so if the session stops, just Run All again (it resumes).
Expected total: roughly 4-7 GPU hours on a T4 (estimate; the first run will tell you the real per-stage minutes in `results/compute_log.csv`).
Outputs: `{out}/results/*.json`, `results_summary.md`, `figures/`, model adapters in `models/`. The last cell zips results for download.
Nothing here needs your passwords; Hugging Face downloads are public models.
""")]
    if not kag:
        cells.append(cell("code", "from google.colab import drive\ndrive.mount('/content/drive')\n"))
    cells += [
        cell("code", "%%bash\npip install -q peft captum sacrebleu pytesseract sentence-transformers pdfplumber tabulate umap-learn 2>&1 | tail -2\n# Kaggle's image ships torchao 0.10, which peft rejects when creating LoRA layers; peft only uses it if installed\npip uninstall -y -q torchao 2>&1 | tail -1\n# 4-bit loading of the 7B baseline and the Phi-4 judge (round 4) needs bitsandbytes, which the image does not ship\npip install -q -U 'bitsandbytes>=0.46.1' 2>&1 | tail -1\npython -c 'import bitsandbytes as b; print(b.__version__)'\n(apt-get install -y -qq tesseract-ocr > /dev/null 2>&1 && echo tesseract ok) || echo 'tesseract not installed (OCR stage will be skipped)'\n"),
        cell("code", f"""import base64, io, os, zipfile
CODE_B64 = "{pack()}"
os.makedirs('{work}/fairness-audit', exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE_B64))).extractall('{work}/fairness-audit')
os.chdir('{work}/fairness-audit')
RAW = '{'/kaggle/tmp/raw' if kag else work + '/raw'}'; OUT = '{out}'  # raw data outside /kaggle/working so it is not saved as output
os.environ.update(DATA_ROOT=RAW, OUTPUT_ROOT=OUT)
os.makedirs(RAW, exist_ok=True); os.makedirs(OUT, exist_ok=True)
print('code unpacked; DATA_ROOT', RAW, 'OUTPUT_ROOT', OUT)
"""),
        cell("code", """# Optional resume: if a previous run's output is attached as a Kaggle input (dataset or kernel output), restore it.
import glob, shutil
for cand in sorted(glob.glob('/kaggle/input/**/out/results', recursive=True) + glob.glob('/kaggle/input/*/results'), key=len):
    base = os.path.dirname(cand)
    for sub in ('results', 'data_v2', 'models', 'figures'):
        if os.path.isdir(os.path.join(base, sub)):
            shutil.copytree(os.path.join(base, sub), os.path.join(OUT, sub), dirs_exist_ok=True, ignore=shutil.ignore_patterns('*_error.txt'))
    print('restored previous state from', base)  # several attached runs are merged (later files overwrite earlier ones)
"""),
        cell("code", """# Download raw data (BABE + CUAD from GitHub, WNC from Stanford). CLAUDETTE (LexGLUE) is fetched inside the data stage.
import subprocess, shutil, urllib.request, zipfile, os
sh = lambda c: subprocess.run(c, shell=True)
if not os.path.exists(f'{RAW}/BABE'):
    sh(f'git clone --depth 1 https://github.com/Media-Bias-Group/Neural-Media-Bias-Detection-Using-Distant-Supervision-With-BABE.git {RAW}/babe_repo')
    os.symlink(f'{RAW}/babe_repo/data', f'{RAW}/BABE')
if not os.path.exists(f'{RAW}/CUAD/data.zip'):
    sh(f'git clone --depth 1 https://github.com/TheAtticusProject/cuad.git {RAW}/cuad_repo')
    os.makedirs(f'{RAW}/CUAD', exist_ok=True); shutil.copy(f'{RAW}/cuad_repo/data.zip', f'{RAW}/CUAD/data.zip')
if not os.path.exists(f'{RAW}/WNC'):
    try:
        urllib.request.urlretrieve('https://nlp.stanford.edu/projects/bias/bias_data.zip', f'{RAW}/wnc.zip')
        os.makedirs(f'{RAW}/WNC', exist_ok=True); zipfile.ZipFile(f'{RAW}/wnc.zip').extractall(f'{RAW}/WNC')
    except Exception as e:
        print('WNC download failed:', e, '-> upload bias_data.zip contents to', f'{RAW}/WNC', 'and re-run; WNC stages will be skipped meanwhile')
print(os.listdir(RAW))
"""),
        cell("code", "!python -m pytest -q tests/test_splits.py tests/test_verify.py tests/test_orchestrator.py 2>&1 | tail -3" if False else "!python -m pytest -q tests/test_verify.py tests/test_orchestrator.py 2>&1 | tail -3"),
    ]
    plan = [("1 Data v2 + router shortcut audit + baselines (CPU, minutes)", "data audit baselines"),
                          ("2 Detectors: RoBERTa/DeBERTa (news), LegalBERT (legal), cross-dataset (GPU, ~1-2 h)", "detectors"),
                          ("3 Explanations: IG vs baselines, plausibility + faithfulness (GPU, ~20 min)", "explain"),
                          ("4 Revision: LoRA-SFT vs FLAN-T5 vs prompted vs baselines (GPU, ~1.5-2.5 h)", "revision"),
                          ("5 DPO with verifier reward + reward-hacking check (GPU, ~1 h)", "dpo"),
                          ("6 Legal revision + human-rating sheet (GPU, ~15 min)", "legal"),
                          ("7 End-to-end ablations (GPU, ~30 min)", "ablation"),
                          ("8 OCR robustness (CPU/GPU, ~10 min)", "ocr"),
                          ("9 Detectors under random / grouped / leave-one-outlet-out splits vs TF-IDF + zero-shot (GPU, ~45 min)", "detectors_grouped"),
                          ("10 Per-item re-scoring of saved revision outputs, for bootstrap CIs (GPU, ~15 min)", "revision_rescore")]
    for title, st in plan:
        if stages is not None:
            keep = [x for x in st.split() if x in stages]
            if not keep:
                continue
            st = " ".join(keep)
        cells.append(cell("markdown", f"## {title}"))
        cells.append(cell("code", f"!python scripts/run_stage.py --config {config} --stages {st} --keep-going"))
    known = {x for _, st in plan for x in st.split()}
    extra = [x for x in (stages or []) if x not in known]  # stages added later (e.g. stages_v2) run in the order given
    if extra:
        cells.append(cell("markdown", "## Additional stages"))
        cells.append(cell("code", f"!python scripts/run_stage.py --config {config} --stages {' '.join(extra)} --keep-going"))
    cells += [cell("markdown", "## 11 Report + download bundle"),
              cell("code", f"""!python -c "import sys; sys.path.insert(0,'src'); from fairaudit.pipeline import report; print(report.build())"
import shutil, glob, os
bundle = '{work}/fairaudit_results'
os.makedirs(bundle, exist_ok=True)
for pat in ['results', 'figures', 'data_v2/DATASHEET.md']:
    src = os.path.join(OUT, pat)
    if os.path.isdir(src): shutil.copytree(src, os.path.join(bundle, os.path.basename(src)), dirs_exist_ok=True)
    elif os.path.exists(src): shutil.copy(src, bundle)
for ad in ['lora_sft', 'lora_dpo', 't5']:
    s = os.path.join(OUT, 'models', ad)
    if os.path.isdir(s): shutil.copytree(s, os.path.join(bundle, 'models', ad), dirs_exist_ok=True)
for m in glob.glob(os.path.join(OUT, 'models', '*', 'seed*', 'metrics.json')):
    d = os.path.join(bundle, 'models', os.path.relpath(os.path.dirname(m), os.path.join(OUT, 'models'))); os.makedirs(d, exist_ok=True); shutil.copy(m, d)
print(shutil.make_archive('{work}/fairaudit_results', 'zip', bundle))
""")]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    return nb


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--kaggle-stages":
        out = Path(sys.argv[2])
        rest = sys.argv[3:]
        config = "configs/kaggle.yaml"
        if "--config" in rest:
            i = rest.index("--config"); config = rest[i + 1]; rest = rest[:i] + rest[i + 2:]
        out.write_text(json.dumps(build("kaggle", stages=rest or None, config=config)))
        print(out)
        sys.exit(0)
    for plat in ("kaggle", "colab"):
        p = ROOT / "notebooks" / f"{plat}_runner.ipynb"
        p.write_text(json.dumps(build(plat)))
        print(p, p.stat().st_size // 1024, "KB")
