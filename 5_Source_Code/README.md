# Phase 2: Emotion, Genre and Time Trends in Urdu Podcasts

| Deliverable | File |
|---|---|
| 1. Notebook with all code and outputs | `Phase2_Experiments.ipynb` (executed on a Colab T4 GPU, with discussion cells) |
| 2. Report, 4 pages, IEEE two-column | `report/Phase2_Report.pdf` (rebuild: `python report/make_report.py`; names and links in `report/report_meta.json`) |
| 2b. Same report in the official IEEE template (IEEEtran LaTeX) | `report/Phase2_Report_IEEE_overleaf.zip`: on Overleaf use New Project > Upload Project. Source: `report/ieee/main.tex`; rebuild with `python report/make_ieee_tex.py`. If it goes over 4 pages, set `\showaefalse` at the top of `main.tex` |
| Day-7 half-page plan | `report/Phase2_Plan.pdf` (rebuild: `python report/make_plan.py`) |
| 3. Streamlit app (code + weights, no data) | Live app: https://urdu-podcast-emotion-app-dhxphw76ykmr9qgelgbndc.streamlit.app/; code: `streamlit_app/`, published at https://github.com/Burhan-Raza/urdu-podcast-emotion-app (deployment steps in `streamlit_app/README.md`) |
| 4. Contribution statement | `CONTRIBUTION.md` (draft; fill in) |
| Figures and result tables | `outputs/` |

## Requirement checklist (brief section 5)
- **Task 1:** XLM-R (mean and CLS pooling), MiniLM and Word2Vec embeddings, cached in fp16. Original vs corrected transcript studied with a simulated-error proxy, because the release has no original `transcript` column; the code uses the real column automatically if it exists. Autoencoder and PCA plots coloured by emotion and by genre.
- **Task 2:** logistic regression baseline and a PyTorch MLP, trained on Qwen labels and on human labels, evaluated on human labels of held-out episodes. Cohen's kappa, Qwen-vs-human confusion matrix, emotions Qwen misses, 12-class vs 7-class comparison.
- **Task 3:** clip-level and episode-level genre (majority vote and mean probability), episode-independent splits, per-genre F1 and confusions.
- **Task 4:** 5-minute bins, per-genre trends with 95% bootstrap CIs (Qwen and human), transition matrices, permutation tests with Holm correction, and where the two label sets disagree.
- **Task 5:** Streamlit app with CSV validation, progress bar, cached model, downloadable table, trend chart and timeline. It processes 150 clips in 14-19 s on a laptop CPU. A screenshot on a held-out episode is in `outputs/app_screenshot.png`.
- **Advanced:** A (focal loss and class-balanced sampler from scratch), B (noise-transition forward correction), C (attention over neighbouring clips). Audio fusion is not possible: the release contains no audio embeddings.
- **Standards:** hypotheses H1-H3, baseline plus 4 ablations, 3 seeds (mean ± std), a Qwen column and a human column in every table, a confusion matrix and per-class F1 for the best emotion and best genre models, 15 explained errors, several negative results, fixed seeds.

## Reproduce
- **Colab (recommended):** open `Phase2_Experiments.ipynb`, choose a T4 GPU, upload `cleaned_data.zip` (the CSV folder) to `/content`, then Run all (about 30-40 min).
- **Locally:** `pip install -r requirements.txt`, put the CSVs in `data/cleaned/`, then run `python build_notebook.py --execute`. The notebook is assembled from `stages/s00..s09`.

**Data rule:** `data/`, `work/`, `*.zip` and `colab_upload/` are git-ignored and must not be uploaded anywhere public.
