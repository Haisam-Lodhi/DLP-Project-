# %% [markdown]
# ## 9. Best models: confusion matrix, per-class F1, error analysis, export for the app
# The "best" emotion model is the single-clip or context configuration with the highest mean human-label macro-F1 over the 3 test splits (the selection reuses the same three test splits, so the winner's score is slightly optimistic; differences between close contenders are within one std and should not be over-read).

# %%
CAND = {}     # name -> (prediction tag, per-seed human-trained metrics, embedding keys, training kwargs)
for k, d in T12.items():
    if "MLP" in k and "human" in d: CAND[k] = (f"mlp|{k.split(' | ')[1]}", d["human"], ENCODERS[k.split(' | ')[1]], {})
ABL_KEYS = {name: (keys, kw) for name, keys, kw in abl_cfg}
for k, d in ABL.items():
    if "human" in d and "reference" not in k: CAND[k] = (k, d["human"], *ABL_KEYS[k])
A_KW = dict(variants)
for k, d in ADV_A.items():
    if "human" in d: CAND[f"{k} [A]"] = (f"A|{k}", d["human"], ["xlmr_mean"], A_KW[k])
for k, d in CTX.items():
    if "human" in d: CAND[k] = ("C|ctx w=" + k.split("±")[1][0], d["human"], ["xlmr_mean"], None)
rank = sorted(((np.mean([r["macro_f1"] for r in v[1]]), k) for k, v in CAND.items()), reverse=True)
print("human-trained candidates ranked by mean macro-F1:"); [print(f"  {f:.3f}  {k}") for f, k in rank]
BEST_NAME = rank[0][1]; BEST_TAG = CAND[BEST_NAME][0]
# the app can only re-create transformer embeddings (no Word2Vec model is shipped) and works clip by clip
single = [(f, k) for f, k in rank if CAND[k][3] is not None and all(x.split("_")[0] in ("xlmr", "minilm") for x in CAND[k][2])]
BEST_SINGLE = single[0][1]; BEST_SINGLE_TAG = CAND[BEST_SINGLE][0]
print("best overall:", BEST_NAME, "| best single-clip model (used in the app):", BEST_SINGLE)

def pooled(tag, ls="human"):
    t, p, ix, pr = [], [], [], []
    for s in SEEDS:
        d = PRED[(tag, ls, s)]; ix.append(d["idx"]); t.append(np.array(EMO12, dtype=object)[yh[d["idx"]]]); p.append(d["pred"])
    return np.concatenate(ix), np.concatenate(t), np.concatenate(p)
ix_b, t_b, p_b = pooled(BEST_TAG)
rep = pd.DataFrame(classification_report(t_b, p_b, labels=EMO12, output_dict=True, zero_division=0)).T.round(3)
print("\nPer-class precision / recall / F1 of the best emotion model (3 test splits pooled)"); print(rep.to_string())
cmE = confusion_matrix(t_b, p_b, labels=EMO12); cmn = cmE / np.maximum(cmE.sum(1, keepdims=True), 1)
fig, ax = plt.subplots(figsize=(7.2, 6)); im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(12)); ax.set_xticklabels(EMO12, rotation=45, ha="right"); ax.set_yticks(range(12)); ax.set_yticklabels(EMO12)
for i in range(12):
    for j in range(12): ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=6, color="white" if cmn[i, j] > .5 else "black")
ax.set_xlabel("predicted"); ax.set_ylabel("true (human), row-normalised"); ax.set_title(f"Best emotion model: {BEST_NAME}", fontsize=8); plt.colorbar(im); plt.tight_layout()
plt.savefig(OUT_DIR / "fig_emotion_confusion.png", dpi=170); plt.show()
fig, ax = plt.subplots(figsize=(6, 3)); f1c = rep.loc[EMO12, "f1-score"]; ax.bar(EMO12, f1c.values); ax.set_xticklabels(EMO12, rotation=60, ha="right"); ax.set_ylabel("F1"); ax.set_title("Per-class F1, best emotion model"); plt.tight_layout()
plt.savefig(OUT_DIR / "fig_emotion_f1.png", dpi=160); plt.show()
pairs = pd.Series({(EMO12[i], EMO12[j]): cmE[i, j] for i in range(12) for j in range(12) if i != j}).sort_values(ascending=False).head(8); print("\nmost frequent confusions (true, predicted):\n", pairs.to_string())

# %% [markdown]
# ### Error analysis: 15 concrete misclassified clips
# One misclassified clip is sampled (seeded) from each of the most frequent confusion types so that the examples cover the failure modes rather than only the commonest one. Each row carries an automatic *tag*; the written explanation is in the discussion below the table.

# %%
rng_e = np.random.RandomState(7); ERR = pd.DataFrame({"row": ix_b, "true": t_b, "pred": p_b}); ERR = ERR[ERR.true != ERR.pred]
ERR["qwen"] = M.qwen.values[ERR.row]; ERR["n_words"] = M.text.str.split().str.len().values[ERR.row]
def tag_row(r):
    tg = []
    if r.pred == "neutral": tg.append("missed emotion (predicted neutral)")
    elif r.true == "neutral": tg.append("over-reading neutral speech")
    else: tg.append(f"confusable pair {r.true}->{r.pred}")
    if r.n_words < 15: tg.append("very short text")
    if r.n_words > 90: tg.append("long clip (mixed emotion possible)")
    if r.qwen == r.pred: tg.append("same error as Qwen")
    return "; ".join(tg)
ERR["tag"] = ERR.apply(tag_row, axis=1)
groups = ERR.groupby(["true", "pred"]).size().sort_values(ascending=False).head(15).index.tolist()
samp = [ERR[(ERR.true == a) & (ERR.pred == b)].sample(1, random_state=int(rng_e.randint(1e6))).iloc[0] for a, b in groups]
ERR15 = pd.DataFrame(samp).reset_index(drop=True)
ERR15["episode"] = [M.episode.values[r][:38] for r in ERR15.row]; ERR15["genre"] = [M.genre_ep.values[r] for r in ERR15.row]
ERR15["start_min"] = [round(M.start_min.values[r], 1) for r in ERR15.row]; ERR15["text"] = [M.text.values[r][:110] + "…" for r in ERR15.row]
pd.set_option("display.max_colwidth", 120, "display.width", 250)
print(ERR15[["episode", "start_min", "genre", "true", "pred", "qwen", "tag", "text"]].to_string())
ERR15.drop(columns=["row"]).to_csv(OUT_DIR / "error_analysis_15.csv", index=False, encoding="utf-8-sig")
print("\nshare of all errors by tag:"); print(ERR.tag.str.split("; ").explode().str.replace(r"confusable pair .*", "confusable pair", regex=True).value_counts(normalize=True).round(3).to_string())

# %% [markdown]
# ### Export the best single-clip model for the Streamlit app
# Weights and the standardiser statistics only; no data, audio or labels are exported.

# %%
def export_app_model(keys, kw, path):
    m, _ = SPL[0]; X = feats(keys); Xs, sc = prep(X, m["train"]); tr = m["train"] & (yh >= 0); va = m["val"] & (yh >= 0)
    mdl = fit_mlp(Xs[tr], yh[tr], Xs[va], yh[va], 12, 0, **kw)
    te = m["test"] & (yh >= 0); P = predict_proba(mdl, Xs[te]); f = metrics(np.array(EMO12, dtype=object)[yh[te]], np.array(EMO12, dtype=object)[P.argmax(1)], EMO12)
    torch.save({"state_dict": {k: v.cpu() for k, v in mdl.state_dict().items()}, "mean": sc.mean_.astype(np.float32), "scale": sc.scale_.astype(np.float32), "classes": EMO12, "keys": keys, "hidden": 512, "seed0_test": f}, path)
    return f
APP_KEYS, APP_KW = CAND[BEST_SINGLE][2], CAND[BEST_SINGLE][3]
APP_DIR = ROOT / "streamlit_app"; (APP_DIR / "model").mkdir(parents=True, exist_ok=True)
f_app = export_app_model(APP_KEYS, APP_KW, APP_DIR / "model" / "emotion_mlp.pt"); json.dump(sorted(e for e, r in SPL[0][1].items() if r == "test"), open(OUT_DIR / "seed0_test_episodes.json", "w"), indent=0)
print("exported", BEST_SINGLE, APP_KEYS, "seed-0 test metrics:", {k: round(v, 3) for k, v in f_app.items()})

# %% [markdown]
# ### Save every result table (CSV) for the report

# %%
TABLES = {"t1_knn_purity": df_knn, "t1_original_vs_corrected": df_orig, "t2_main_12class": df_main12, "t2_main_7class_view": df_main7, "t2_ablations": df_abl,
          "t2_7class_setting": df_c7, "t2_qwen_recall_vs_human": rec.reset_index().rename(columns={"index": "emotion"}), "t3_genre": df_gen,
          "t4_slopes": df_slope, "t4_permutation_human_vs_qwen": cmp_, "t4_qwen_vs_human_trends": df_dis, "adv_A_imbalance": dfA, "adv_B_noisy": dfB,
          "adv_C_context": dfC, "adv_C_trend_error": df_trend_err, "best_emotion_per_class": rep.reset_index().rename(columns={"index": "class"})}
for k, v in TABLES.items(): v.to_csv(OUT_DIR / f"{k}.csv", index=False, encoding="utf-8-sig")
SUMMARY = {"kappa_all": float(kappa_all), "kappa_collapsed7": float(cohen_kappa_score(to7(hn), qn)), "qwen_missed": qwen_missed, "n_clips": int(len(M)),
           "n_episodes": int(M.episode.nunique()), "best_emotion_model": BEST_NAME, "best_single_model": BEST_SINGLE, "best_genre_model": best_g,
           "app_model_seed0_test": {k: float(v) for k, v in f_app.items()}, "perm_omnibus_p": {k: float(v[1]) for k, v in PERM.items()},
           "ae_mse": float(mse_ae), "pca_mse": float(mse_pca), "genre_classes": GEN_CLASSES}
json.dump(SUMMARY, open(OUT_DIR / "summary.json", "w"), indent=1); print(json.dumps(SUMMARY, indent=1))
