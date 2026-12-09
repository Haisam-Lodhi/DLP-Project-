# %% [markdown]
# ## 4. Task 2: Emotion classification
# **Hypotheses.**
# * **H1 (label quality):** a classifier trained on the human labels beats the same classifier trained on Qwen labels, when both are scored against human labels of held-out episodes, because Qwen labels 90% of clips neutral and has no sarcastic / contempt / hopeful / excited / sympathetic classes at all.
# * **H2 (model):** a non-linear PyTorch MLP on frozen embeddings beats logistic regression.
# * **H3 (context, advanced component):** neighbouring clips carry emotion information that a single clip does not.
#
# Every number below is mean ± std over 3 seeds (3 different episode splits and 3 initialisations); the test set is always human-labelled, held-out episodes.

# %%
PRED = {}      # (tag, seed) -> dict(idx=test row indices, pred=array of emotion names, prob=optional)
RES = collections.defaultdict(dict)   # RES[table_row][column] = list of per-seed metric dicts

def run_emotion(tag, keys, clf, labelset, seed, loss="ce", sampler=False, epochs=20, forward_T=None, hidden=512, store=True):
    """Train on `labelset` ('human' | 'qwen' | 'human7'), evaluate on human labels of held-out episodes. Returns per-seed metrics."""
    m, _ = SPL[seed]
    X = feats(keys); Xs, _ = prep(X, m["train"])
    y = {"human": yh, "qwen": yq, "human7": y7h}[labelset]
    classes = EMO7 if labelset in ("qwen", "human7") else EMO12
    tr = m["train"] & (y >= 0); va = m["val"] & (y >= 0); te = np.where(m["test"] & (yh >= 0))[0]
    if clf == "lr":
        model = fit_lr(Xs[tr], y[tr], seed); P = np.zeros((len(te), len(classes))); P[:, model.classes_] = model.predict_proba(Xs[te])
    else:
        model = fit_mlp(Xs[tr], y[tr], Xs[va], y[va], len(classes), seed, loss=loss, sampler=sampler, epochs=epochs, forward_T=forward_T, hidden=hidden)
        P = predict_proba(model, Xs[te])
    pred = np.array(classes, dtype=object)[P.argmax(1)]
    truth = np.array(EMO12, dtype=object)[yh[te]]
    r12 = metrics(truth, pred, EMO12)                       # 12-class view (a 7-class model can never predict 5 of the classes)
    r7 = metrics(to7(truth), to7(pred), EMO7)               # 7-class view (both sides collapsed to Qwen's label set)
    if store: PRED[(tag, labelset, seed)] = dict(idx=te, pred=pred, prob=P, classes=classes)
    return r12, r7

def table(rows, title, cols=("qwen", "human"), metric=("macro_f1", "uar")):
    out = []
    for name, d in rows.items():
        line = {"model": name}
        for c in cols:
            if c in d:
                a = agg([x for x in d[c]])
                for mt in metric: line[f"{c}:{mt}"] = fmt(a[mt])
        out.append(line)
    df = pd.DataFrame(out); print("\n" + title); print(df.to_string(index=False)); return df

def sweep(name, keys, clf, labelsets=("qwen", "human"), **kw):
    d12, d7 = {}, {}
    for ls in labelsets:
        rr = [run_emotion(f"{name}", keys, clf, ls, s, **kw) for s in SEEDS]
        d12[ls] = [r[0] for r in rr]; d7[ls] = [r[1] for r in rr]
    return d12, d7

# %% [markdown]
# ### 4.1 Baseline (logistic regression) vs neural network (MLP), three encoders
# %%
ENCODERS = {"XLM-R mean": ["xlmr_mean"], "MiniLM mean": ["minilm_mean"]}
if "w2v_mean" in EMB: ENCODERS["Word2Vec"] = ["w2v_mean"]
T12, T7 = {}, {}
for enc, keys in ENCODERS.items():
    for clf in ("lr", "mlp"):
        t0 = time.time(); a, b = sweep(f"{clf}|{enc}", keys, clf)
        T12[f"{'LogReg' if clf=='lr' else 'MLP'} | {enc}"] = a; T7[f"{'LogReg' if clf=='lr' else 'MLP'} | {enc}"] = b
        print(f"  done {clf} {enc} in {time.time()-t0:.0f}s", flush=True)
df_main12 = table(T12, "Table 1. 12-class emotion, evaluated on human labels of held-out episodes (mean ± std, 3 seeds)")
df_main7 = table(T7, "Table 1b. Same models scored in the 7-class space (human labels collapsed with TO7)")

# %% [markdown]
# ### 4.2 Ablations: pooling, encoder combination, loss
# * pooling: mean vs CLS token (XLM-R)
# * encoder combination: XLM-R + MiniLM concatenated
# * loss: plain cross-entropy vs class-weighted cross-entropy

# %%
ABL = {}
abl_cfg = [("MLP | XLM-R CLS pooling", ["xlmr_cls"], {}), ("MLP | XLM-R mean+MiniLM concat", ["xlmr_mean", "minilm_mean"], {}),
           ("MLP | XLM-R mean, weighted CE", ["xlmr_mean"], {"loss": "wce"})]
for name, keys, kw in abl_cfg:
    ABL[name], _ = sweep(name, keys, "mlp", **kw)
ABL = {"MLP | XLM-R mean (reference)": T12["MLP | XLM-R mean"], **ABL}
df_abl = table(ABL, "Table 2. Ablations (12-class, human-labelled held-out episodes)")

# %% [markdown]
# ### 4.3 How well do Qwen's labels agree with the human labels?
# %%
ok = (yh >= 0) & (yq >= 0)
qn = np.array(EMO7, dtype=object)[yq[ok]]; hn = np.array(EMO12, dtype=object)[yh[ok]]
kappa_all = cohen_kappa_score(hn, qn)
print(f"Cohen's kappa (Qwen vs human, all {ok.sum()} clips): {kappa_all:.3f} | raw agreement: {(hn == qn).mean():.3f}")
print(f"kappa after collapsing the human labels to Qwen's 7 classes: {cohen_kappa_score(to7(hn), qn):.3f}")
mt = SPL[0][0]["test"][ok]
print(f"kappa on the seed-0 test episodes only: {cohen_kappa_score(hn[mt], qn[mt]):.3f}")
# per-emotion recall of Qwen against the human label ("which emotions does Qwen miss?")
rec = pd.DataFrame({"human_n": pd.Series(hn).value_counts()})
rec["qwen_says_same"] = [((hn == e) & (qn == e)).sum() for e in rec.index]
rec["qwen_says_neutral"] = [((hn == e) & (qn == "neutral")).sum() for e in rec.index]
rec["recall"] = (rec.qwen_says_same / rec.human_n).round(3); rec["share_called_neutral"] = (rec.qwen_says_neutral / rec.human_n).round(3)
print(rec.sort_values("human_n", ascending=False).to_string())
cm = pd.crosstab(pd.Series(hn, name="human"), pd.Series(qn, name="qwen")).reindex(index=EMO12, columns=EMO7, fill_value=0)
fig, ax = plt.subplots(figsize=(6.4, 5.2)); cmn = cm.div(cm.sum(1).clip(lower=1), 0)
im = ax.imshow(cmn.values, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(7)); ax.set_xticklabels(EMO7, rotation=45, ha="right"); ax.set_yticks(range(12)); ax.set_yticklabels(EMO12)
for i in range(12):
    for j in range(7): ax.text(j, i, f"{cmn.values[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if cmn.values[i, j] > .5 else "black")
ax.set_xlabel("Qwen label"); ax.set_ylabel("human label (row-normalised)"); ax.set_title(f"Qwen vs human, kappa = {kappa_all:.2f}"); plt.colorbar(im); plt.tight_layout()
plt.savefig(OUT_DIR / "fig_qwen_vs_human_confusion.png", dpi=160); plt.show()
qwen_missed = rec[rec.recall < 0.05].index.tolist(); print("emotions Qwen (almost) never gets right:", qwen_missed)

# %% [markdown]
# ### 4.4 12-class vs 7-class setting
# Qwen predicts 7 classes. We train the same MLP three ways and score all of them on the human labels collapsed to 7 classes:
# (a) on Qwen's 7-class labels, (b) on the human labels collapsed to 7 classes, (c) on the full 12 human classes, with predictions collapsed afterwards.

# %%
rows7 = {}
r = {"qwen": [run_emotion("c7a", ["xlmr_mean"], "mlp", "qwen", s)[1] for s in SEEDS]}
r["human"] = [run_emotion("c7b", ["xlmr_mean"], "mlp", "human7", s)[1] for s in SEEDS]
r12_collapsed = [run_emotion("c7c", ["xlmr_mean"], "mlp", "human", s)[1] for s in SEEDS]
rows7["MLP | 7-class (Qwen labels | human labels collapsed to 7)"] = r
rows7["MLP | 12-class human labels, predictions collapsed to 7"] = {"human": r12_collapsed}
df_c7 = table(rows7, "Table 3. 7-class evaluation (human labels collapsed to 7 classes)")
t12 = agg([x[0] for x in [run_emotion("c12", ["xlmr_mean"], "mlp", "human", s, store=False) for s in SEEDS]])
print("\nSame MLP scored in the full 12-class space: macro-F1 =", fmt(t12["macro_f1"]), " UAR =", fmt(t12["uar"]))
