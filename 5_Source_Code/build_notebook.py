"""Assemble stages/sNN_*.py into Phase2_Experiments.ipynb (and optionally execute it).  python build_notebook.py [--execute]"""
import glob, os, re, sys, nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell
here = os.path.dirname(os.path.abspath(__file__))
nb = new_notebook(); nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
extra = os.path.join(here, "commentary")                      # optional markdown written after looking at results: commentary/sNN.md
only = None; outname = "Phase2_Experiments.ipynb"
for a in sys.argv:
    if a.startswith("--only="): only = a[7:].split(",")
    if a.startswith("--out="): outname = a[6:]
for f in sorted(glob.glob(os.path.join(here, "stages", "s*.py"))):
    if only and os.path.basename(f)[1:3] not in only: continue
    src = open(f, encoding="utf-8").read()
    for part in re.split(r"(?m)^# %%", src):
        if not part.strip(): continue
        if part.startswith(" [markdown]"):
            body = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in part.split("\n")[1:]).strip()
            nb.cells.append(new_markdown_cell(body))
        else: nb.cells.append(new_code_cell(part.strip("\n")))
    c = os.path.join(extra, os.path.basename(f)[:3] + ".md")
    if os.path.exists(c): nb.cells.append(new_markdown_cell(open(c, encoding="utf-8").read()))
if only:
    nb.cells.insert(0, new_markdown_cell("""# Colab GPU: embeddings only
Runtime > Change runtime type > T4 GPU. Upload `cleaned_data.zip` (the folder of CSVs zipped) to `/content`, run all cells, then download `embeddings.zip` and unzip it into the project's `work/` folder."""))
    nb.cells.insert(1, new_code_cell("""import zipfile, os
assert os.path.exists('/content/cleaned_data.zip'), 'upload cleaned_data.zip to /content first'
zipfile.ZipFile('/content/cleaned_data.zip').extractall('/content/data/')
print(os.listdir('/content/data'))"""))
    nb.cells.append(new_code_cell("""import shutil; shutil.make_archive('/content/embeddings', 'zip', str(WORK_DIR))
try:
    from google.colab import files; files.download('/content/embeddings.zip')
except Exception as e: print('download /content/embeddings.zip manually', e)"""))
if not only:
    nb.cells.insert(0, new_markdown_cell("""## How to run on Colab (free GPU)
1. Runtime > Change runtime type > **T4 GPU**.
2. Upload to `/content`: `cleaned_data.zip` (the CSV folder) and, optionally, `embeddings.zip` (cached `emb_*.npy`; if absent the notebook computes them, about 10 min on GPU).
3. Runtime > Run all. At the end `results.zip` (figures, tables, app weights) is downloaded."""))
    nb.cells.insert(1, new_code_cell("""import zipfile, os
if os.path.exists('/content'):
    if os.path.exists('/content/cleaned_data.zip') and not os.path.isdir('/content/data/cleaned'): zipfile.ZipFile('/content/cleaned_data.zip').extractall('/content/data/')
    if os.path.exists('/content/embeddings.zip'):
        try:
            os.makedirs('/content/work', exist_ok=True); zipfile.ZipFile('/content/embeddings.zip').extractall('/content/work'); print('cached embeddings loaded')
        except zipfile.BadZipFile:
            print('embeddings.zip is incomplete (upload not finished?) -> ignored; embeddings will be computed on the GPU instead')"""))
    nb.cells.append(new_code_cell("""import shutil
if IN_COLAB:
    os.makedirs('/content/pack', exist_ok=True)
    for d in ('outputs', 'streamlit_app/model'): shutil.copytree('/content/' + d, '/content/pack/' + d, dirs_exist_ok=True)
    shutil.make_archive('/content/results', 'zip', '/content/pack')
    from google.colab import files; files.download('/content/results.zip')"""))
out = os.path.join(here, outname)
if "--execute" in sys.argv:
    from nbconvert.preprocessors import ExecutePreprocessor
    os.environ["PYTHONIOENCODING"] = "utf-8"
    ExecutePreprocessor(timeout=None, kernel_name="python3").preprocess(nb, {"metadata": {"path": here}})
nbformat.write(nb, out); print("wrote", out, len(nb.cells), "cells")
