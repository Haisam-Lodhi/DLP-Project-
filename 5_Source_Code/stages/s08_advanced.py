# %% [markdown]
# ## 8. Advanced components
# The provided data contain no audio embeddings (the mp3 clips are not part of the released files), so cross-attention audio fusion is not possible and we do **three** of the four options, all implemented from scratch on top of the cached embeddings:
# * **A. Imbalance-robust training:** focal loss and a class-balanced sampler written by hand, evaluated on the rare emotions.
# * **B. Learning from noisy labels:** the human labels estimate a noise-transition matrix of Qwen's labels; a forward-corrected loss trains a 12-class model from Qwen labels only.
# * **C. Context model:** a self-attention model over neighbouring clips; we test whether context helps classification and the recovered emotion trends.
#
# ### 8.A Imbalance-robust training (hypothesis: balancing raises UAR and rare-class F1 at some cost in precision on neutral)

# %%
RARE = [e for e, _ in pd.Series(M.human[M.human.notna()]).value_counts().sort_values().head(5).items()]; print("rare emotions (5 least frequent):", RARE)
def rare_f1(tag, labelset):
    t, p = [], []
    for s in SEEDS:
        d = PRED[(tag, labelset, s)]; m = SPL[s][0]; t.append(np.array(EMO12, dtype=object)[yh[d["idx"]]]); p.append(d["pred"])
    t, p = np.concatenate(t), np.concatenate(p)
    return float(np.mean(f1_score(t, p, labels=RARE, average=None, zero_division=0)))
ADV_A = {}; RARE_A = {}
variants = [("MLP, cross-entropy (reference)", {}), ("MLP, class-weighted CE", {"loss": "wce"}), ("MLP, focal loss (gamma=2)", {"loss": "focal"}),
            ("MLP, balanced sampler", {"sampler": True}), ("MLP, focal + balanced sampler", {"loss": "focal", "sampler": True})]
for name, kw in variants:
    ADV_A[name], _ = sweep(f"A|{name}", ["xlmr_mean"], "mlp", **kw)
    RARE_A[name] = {ls: rare_f1(f"A|{name}", ls) for ls in ("qwen", "human")}
dfA = table(ADV_A, "Table 5. Imbalance-robust training (12-class, human-labelled held-out episodes)")
dfA["rare-class F1 (qwen|human)"] = [f"{RARE_A[n]['qwen']:.3f} | {RARE_A[n]['human']:.3f}" for n in ADV_A]; print(dfA.to_string(index=False))

# %% [markdown]
# ### 8.B Learning from noisy labels (Qwen labels corrupted -> estimate T from human labels)
# `T[i, j] = P(Qwen says j | human says i)` is estimated on the **training episodes** only (add-one smoothing). The model predicts the 12 clean classes; the loss is the forward-corrected likelihood `-log( softmax(f(x))^T T )[qwen label]`. It never sees a human label as a training target, only to estimate T and to pick the best epoch on the (human-labelled) validation episodes.

# %%
def estimate_T(seed):
    m = SPL[seed][0]; ok = m["train"] & (yh >= 0) & (yq >= 0); C = np.ones((12, 7))
    np.add.at(C, (yh[ok], yq[ok]), 1); return C / C.sum(1, keepdims=True), C
T0, C0 = estimate_T(0)
fig, ax = plt.subplots(figsize=(5.6, 4.8)); im = ax.imshow(T0, cmap="Reds", vmin=0, vmax=1); ax.set_xticks(range(7)); ax.set_xticklabels(EMO7, rotation=45, ha="right"); ax.set_yticks(range(12)); ax.set_yticklabels(EMO12)
for i in range(12):
    for j in range(7): ax.text(j, i, f"{T0[i, j]:.2f}", ha="center", va="center", fontsize=6)
ax.set_xlabel("Qwen label (noisy)"); ax.set_ylabel("human label (clean)"); ax.set_title("Estimated noise-transition matrix T (seed 0 train episodes)", fontsize=8); plt.colorbar(im); plt.tight_layout()
plt.savefig(OUT_DIR / "fig_noise_transition.png", dpi=160); plt.show()

def run_noisy(seed):
    m = SPL[seed][0]; T, _ = estimate_T(seed); Xs, _ = prep(feats(["xlmr_mean"]), m["train"])
    tr = m["train"] & (yq >= 0); va = m["val"] & (yh >= 0); te = np.where(m["test"] & (yh >= 0))[0]
    mdl = fit_mlp(Xs[tr], yq[tr], Xs[va], yh[va], 12, seed, forward_T=T); P = predict_proba(mdl, Xs[te])
    pred = np.array(EMO12, dtype=object)[P.argmax(1)]; truth = np.array(EMO12, dtype=object)[yh[te]]
    PRED[("B|forward-corrected", "qwen", seed)] = dict(idx=te, pred=pred, prob=P, classes=EMO12)
    return metrics(truth, pred, EMO12), metrics(to7(truth), to7(pred), EMO7)
rrB = [run_noisy(s) for s in SEEDS]
ADV_B = {"MLP on Qwen labels, plain CE (7 classes)": {"qwen": ADV_A["MLP, cross-entropy (reference)"]["qwen"]},
         "MLP on Qwen labels, forward-corrected (12 classes)": {"qwen": [r[0] for r in rrB]},
         "MLP on human labels, CE (upper reference)": {"human": ADV_A["MLP, cross-entropy (reference)"]["human"]}}
dfB = table(ADV_B, "Table 6. Noisy-label correction (12-class, human-labelled held-out episodes)")
print("rare-class F1 with forward correction:", round(rare_f1("B|forward-corrected", "qwen"), 3), "| plain Qwen:", round(RARE_A["MLP, cross-entropy (reference)"]["qwen"], 3))

# %% [markdown]
# ### 8.C Sequence model with attention over neighbouring clips
# For clip *i* the model sees clips *i-w ... i+w* of the same episode (padding masked). Each embedding is projected to 192-d, a learned relative-position embedding is added, one multi-head self-attention layer mixes the window, and the centre position is classified. `w = 0` is the same network with no context (a fair control). Besides clip-level F1, we check whether context improves the **trend analysis**: the mean absolute error between the predicted and the true emotion-share curve of every test episode (5-min bins).

# %%
def neighbour_index(w):
    offs = np.arange(-w, w + 1); idx = np.arange(len(M))[:, None] + offs[None, :]
    inb = (idx >= 0) & (idx < len(M)); idx = np.clip(idx, 0, len(M) - 1)
    same = inb & (ep_of[idx] == ep_of[:, None]); return np.where(same, idx, -1), offs

class CtxNet(nn.Module):
    def __init__(self, d_in, n_out, w, d=192, heads=4, drop=0.3):
        super().__init__(); self.w = w
        self.proj = nn.Sequential(nn.Dropout(0.1), nn.Linear(d_in, d), nn.GELU()); self.pos = nn.Embedding(2 * w + 1, d)
        self.att = nn.MultiheadAttention(d, heads, dropout=0.1, batch_first=True); self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(d, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, n_out))
    def forward(self, x, pad):                                  # x: B x W x D ; pad: B x W (True = missing neighbour)
        h = self.proj(x) + self.pos.weight[None]; a, _ = self.att(h, h, h, key_padding_mask=pad, need_weights=False)
        return self.head(self.norm(h + a)[:, self.w])

def gather(Xs, NB, rows):
    ix = NB[rows]; pad = ix < 0; x = Xs[np.where(pad, 0, ix)]; x[pad] = 0; return torch.tensor(x), torch.tensor(pad)

def fit_ctx(Xs, NB, w, y, tr_rows, va_rows, n_cls, seed, epochs=15, bs=512, lr=1e-3):
    if QUICK: epochs = 2
    set_seed(seed); net = CtxNet(Xs.shape[1], n_cls, w).to(DEVICE); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * math.ceil(len(tr_rows) / bs)); best, state = -1, None
    for ep in range(epochs):
        net.train(); perm = np.random.permutation(tr_rows)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]; x, pad = gather(Xs, NB, b); l = F.cross_entropy(net(x.to(DEVICE), pad.to(DEVICE)), torch.tensor(y[b]).to(DEVICE))
            opt.zero_grad(); l.backward(); opt.step(); sched.step()
        pv = ctx_predict(net, Xs, NB, va_rows).argmax(1); f = f1_score(y[va_rows], pv, average="macro", zero_division=0)
        if f > best: best, state = f, {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state); return net.eval()

def ctx_predict(net, Xs, NB, rows, bs=2048):
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            x, pad = gather(Xs, NB, rows[i:i + bs]); out.append(F.softmax(net(x.to(DEVICE), pad.to(DEVICE)), -1).cpu().numpy())
    return np.concatenate(out)

def trend_mae(rows, pred_names, truth_names):
    """mean over test episodes & 5-min bins of 0.5*L1 distance between predicted and true emotion-share vectors"""
    df = pd.DataFrame({"ep": ep_of[rows], "bin": M.bin5.values[rows], "p": pred_names, "t": truth_names}); errs = []
    for (e, b), d in df.groupby(["ep", "bin"]):
        if len(d) < 3: continue
        sp = d.p.value_counts(normalize=True).reindex(EMO12, fill_value=0); st = d.t.value_counts(normalize=True).reindex(EMO12, fill_value=0); errs.append(0.5 * np.abs(sp - st).sum())
    return float(np.mean(errs))

CTX = {}; CTX_TREND = {}
Xfull = feats(["xlmr_mean"])
for w in (0, 2, 4):
    NBw, _ = neighbour_index(w)
    for ls, y, cls in (("qwen", yq, EMO7), ("human", yh, EMO12)):
        rr, tm = [], []
        for s in SEEDS:
            m = SPL[s][0]; Xs, _ = prep(Xfull, m["train"]); tr = np.where(m["train"] & (y >= 0))[0]; va = np.where(m["val"] & (y >= 0))[0]; te = np.where(m["test"] & (yh >= 0))[0]
            net = fit_ctx(Xs, NBw, w, y, tr, va, len(cls), s); P = ctx_predict(net, Xs, NBw, te); pred = np.array(cls, dtype=object)[P.argmax(1)]; truth = np.array(EMO12, dtype=object)[yh[te]]
            rr.append(metrics(truth, pred, EMO12)); tm.append(trend_mae(te, pred, truth))
            PRED[(f"C|ctx w={w}", ls, s)] = dict(idx=te, pred=pred, prob=P, classes=cls)
        CTX.setdefault(f"Context model, window ±{w}" + (" (no context, control)" if w == 0 else ""), {})[ls] = rr; CTX_TREND[(w, ls)] = (np.mean(tm), np.std(tm))
    print(f"  window ±{w} done", flush=True)
dfC = table(CTX, "Table 7. Context (attention over neighbouring clips), 12-class, human-labelled held-out episodes")
# trend error of the single-clip MLP for comparison
mlp_tm = {ls: [trend_mae(PRED[("A|MLP, cross-entropy (reference)", ls, s)]["idx"], PRED[("A|MLP, cross-entropy (reference)", ls, s)]["pred"], np.array(EMO12, dtype=object)[yh[PRED[("A|MLP, cross-entropy (reference)", ls, s)]["idx"]]]) for s in SEEDS] for ls in ("qwen", "human")}
print("\nTable 8. Trend-recovery error (mean 0.5*L1 between predicted and true emotion shares per episode-bin; lower is better)")
rows = [{"model": "single-clip MLP", "qwen-trained": f"{np.mean(mlp_tm['qwen']):.3f} ± {np.std(mlp_tm['qwen']):.3f}", "human-trained": f"{np.mean(mlp_tm['human']):.3f} ± {np.std(mlp_tm['human']):.3f}"}]
for w in (0, 2, 4): rows.append({"model": f"context ±{w}", "qwen-trained": f"{CTX_TREND[(w,'qwen')][0]:.3f} ± {CTX_TREND[(w,'qwen')][1]:.3f}", "human-trained": f"{CTX_TREND[(w,'human')][0]:.3f} ± {CTX_TREND[(w,'human')][1]:.3f}"})
df_trend_err = pd.DataFrame(rows); print(df_trend_err.to_string(index=False))
