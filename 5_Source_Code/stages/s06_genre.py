# %% [markdown]
# ## 5. Task 3: Genre classification (clip level and episode level)
# Genre is a property of the whole episode, so the 49k clips of ~260 genre-labelled episodes carry only ~260 independent labels. The split is by episode (same seeds and splits as Task 2), so clips of one episode never sit in both train and test.
# Genres with fewer than 3 episodes (Music, Education, Traveling; Fitness and Food do not occur) cannot be split by episode and are excluded from training and evaluation. They are listed in the table so that the omission is visible.
# The released CSVs contain no Qwen genre (`llm_genre` is absent), so the Qwen column is "n/a" for this task.

# %%
GEN_COUNT = EP.genre.value_counts()
GEN_CLASSES = sorted(GEN_COUNT[GEN_COUNT >= 3].index.tolist())
print("genres used:", GEN_CLASSES); print("excluded (<3 episodes or unseen):", [g for g in GENRES13 if g not in GEN_CLASSES])
G_IDX = {g: i for i, g in enumerate(GEN_CLASSES)}
yg = np.array([G_IDX.get(g, -1) if isinstance(g, str) else -1 for g in M.genre_ep])

def run_genre(keys, seed, clf="mlp", epochs=20):
    m, _ = SPL[seed]
    X = feats(keys); Xs, _ = prep(X, m["train"])
    tr = m["train"] & (yg >= 0); va = m["val"] & (yg >= 0); te = np.where(m["test"] & (yg >= 0))[0]
    if clf == "lr":
        mdl = fit_lr(Xs[tr], yg[tr], seed); P = np.zeros((len(te), len(GEN_CLASSES))); P[:, mdl.classes_] = mdl.predict_proba(Xs[te])
    else:
        mdl = fit_mlp(Xs[tr], yg[tr], Xs[va], yg[va], len(GEN_CLASSES), seed, loss="wce", epochs=epochs); P = predict_proba(mdl, Xs[te])
    truth = yg[te]; eps = ep_of[te]; pred_clip = P.argmax(1)
    out = {"clip": metrics(np.array(GEN_CLASSES, dtype=object)[truth], np.array(GEN_CLASSES, dtype=object)[pred_clip], GEN_CLASSES)}
    ue = pd.unique(eps); t_ep, vote, avgp = [], [], []
    for e in ue:
        sel = eps == e
        t_ep.append(truth[sel][0]); vote.append(np.bincount(pred_clip[sel], minlength=len(GEN_CLASSES)).argmax()); avgp.append(P[sel].mean(0).argmax())
    g = np.array(GEN_CLASSES, dtype=object)
    out["episode (majority vote)"] = metrics(g[t_ep], g[vote], GEN_CLASSES); out["episode (mean prob.)"] = metrics(g[t_ep], g[avgp], GEN_CLASSES)
    return out, dict(truth_ep=np.array(t_ep), vote=np.array(vote), avgp=np.array(avgp), eps=ue, truth_clip=truth, pred_clip=pred_clip)

GEN_RES, GEN_DETAIL = {}, {}
for name, keys, clf in [("LogReg | XLM-R mean", ["xlmr_mean"], "lr"), ("MLP | XLM-R mean", ["xlmr_mean"], "mlp"), ("MLP | MiniLM mean", ["minilm_mean"], "mlp"),
                        ("MLP | XLM-R CLS (ablation)", ["xlmr_cls"], "mlp"), ("MLP | XLM-R+MiniLM (ablation)", ["xlmr_mean", "minilm_mean"], "mlp")]:
    rr = [run_genre(keys, s, clf) for s in SEEDS]
    GEN_RES[name] = {lvl: agg([r[0][lvl] for r in rr]) for lvl in rr[0][0]}; GEN_DETAIL[name] = [r[1] for r in rr]
rows = []
for name, d in GEN_RES.items():
    for lvl, a in d.items(): rows.append({"model": name, "level": lvl, "human-genre macro-F1": fmt(a["macro_f1"]), "UAR": fmt(a["uar"]), "Qwen-genre": "n/a"})
df_gen = pd.DataFrame(rows); print("Table 4. Genre classification, evaluated on human genre of held-out episodes (mean ± std, 3 seeds)"); print(df_gen.to_string(index=False))

# %% [markdown]
# ### Per-genre F1 and confusions for the best genre model (episode level)
# %%
best_g = max(GEN_RES, key=lambda k: GEN_RES[k]["episode (mean prob.)"]["macro_f1"][0]); print("best genre model:", best_g)
det = GEN_DETAIL[best_g]
tt = np.concatenate([d["truth_ep"] for d in det]); pp = np.concatenate([d["avgp"] for d in det])      # episodes of the 3 test sets pooled for per-class stats
f1s = f1_score(tt, pp, labels=range(len(GEN_CLASSES)), average=None, zero_division=0)
sup = np.bincount(tt, minlength=len(GEN_CLASSES))
print(pd.DataFrame({"genre": GEN_CLASSES, "F1 (episode level)": f1s.round(3), "test episodes (3 splits pooled)": sup}).to_string(index=False))
ttc = np.concatenate([d["truth_clip"] for d in det]); ppc = np.concatenate([d["pred_clip"] for d in det])
print(pd.DataFrame({"genre": GEN_CLASSES, "F1 (clip level)": f1_score(ttc, ppc, labels=range(len(GEN_CLASSES)), average=None, zero_division=0).round(3)}).to_string(index=False))
cmg = confusion_matrix(tt, pp, labels=range(len(GEN_CLASSES)))
fig, ax = plt.subplots(figsize=(6.2, 5.2)); cmn = cmg / np.maximum(cmg.sum(1, keepdims=True), 1)
im = ax.imshow(cmn, cmap="Greens", vmin=0, vmax=1); ax.set_xticks(range(len(GEN_CLASSES))); ax.set_yticks(range(len(GEN_CLASSES)))
ax.set_xticklabels(GEN_CLASSES, rotation=60, ha="right", fontsize=7); ax.set_yticklabels(GEN_CLASSES, fontsize=7)
for i in range(len(GEN_CLASSES)):
    for j in range(len(GEN_CLASSES)): ax.text(j, i, cmg[i, j], ha="center", va="center", fontsize=7)
ax.set_xlabel("predicted"); ax.set_ylabel("true genre"); ax.set_title(f"Episode-level genre confusion ({best_g})", fontsize=8); plt.colorbar(im); plt.tight_layout()
plt.savefig(OUT_DIR / "fig_genre_confusion.png", dpi=160); plt.show()
conf_pairs = sorted([(cmg[i, j], GEN_CLASSES[i], GEN_CLASSES[j]) for i in range(len(GEN_CLASSES)) for j in range(len(GEN_CLASSES)) if i != j], reverse=True)[:5]
print("most frequent confusions (count, true -> predicted):", conf_pairs)
