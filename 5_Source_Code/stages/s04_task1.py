# %% [markdown]
# ## 7. Task 1 (continued): pooling, original vs corrected transcript, and embedding visualisation
# ### 7.1 Which embedding separates the labels? (k-NN purity, no training)
# For 6000 random test clips we look at the 10 nearest training clips (cosine) and report how often the neighbours share the clip's emotion / episode genre. It is a training-free probe of the geometry of each embedding and a complement to the classifier results in Section 4.

# %%
def knn_purity(key, seed=0, n_q=6000, k=10):
    m, _ = SPL[seed]; X = EMB[key].astype(np.float32)
    mu = X[m["train"]].mean(0); Xn = X - mu; Xn /= np.linalg.norm(Xn, axis=1, keepdims=True) + 1e-8
    rng = np.random.RandomState(seed); q = rng.choice(np.where(m["test"])[0], min(n_q, m["test"].sum()), replace=False)
    tr = np.where(m["train"])[0]; S = torch.tensor(Xn[q]) @ torch.tensor(Xn[tr]).T; nn_idx = tr[S.topk(k, 1).indices.numpy()]
    out = {}
    for name, y in (("emotion", yh_k), ("genre", yg_k)):
        ok = y[q] >= 0; out[name] = float(np.mean([(y[nn_idx[i]] == y[q[i]]).mean() for i in np.where(ok)[0]]))
    return out
H_IDX_K = {e: i for i, e in enumerate(EMO12)}
yh_k = np.array([H_IDX_K.get(x, -1) for x in M.human])
_gc = EP.genre.value_counts(); _gcl = sorted(_gc[_gc >= 3].index)
yg_k = np.array([_gcl.index(g) if g in _gcl else -1 for g in M.genre_ep])
base_e = max(np.bincount(yh_k[yh_k >= 0])) / (yh_k >= 0).sum(); base_g = max(np.bincount(yg_k[yg_k >= 0])) / (yg_k >= 0).sum()
rows = [{"embedding": k, "dim": EMB[k].shape[1], **{f"10-NN {n} agreement": round(v, 3) for n, v in knn_purity(k).items()}} for k in EMB]
df_knn = pd.DataFrame(rows); print(df_knn.to_string(index=False)); print(f"(majority-class rates: emotion {base_e:.3f}, genre {base_g:.3f}; random neighbours agree about as often as the class prior squared)")

# %% [markdown]
# ### 7.2 Original vs corrected transcript
# The released files contain only the corrected transcript, so the *real* Whisper-original text is not available to us. If a `transcript` column is ever present (instructor release), the code below uses it directly. Otherwise we **simulate Whisper-style errors** on the corrected text and measure how far embeddings move and how much the downstream F1 drops. The simulated corruptions follow the error types listed in the brief: (i) dropped words, (ii) misspelled / substituted words (a random vocabulary word replaces the original, mimicking wrong names), (iii) a Whisper-like loop (a 3-word span repeated 8-16 times) in 5% of clips. This quantifies the *sensitivity* of each encoder to transcript noise, an upper-bound proxy for the effect of the human corrections. It is not the measured effect of the real corrections, and the report says so.

# %%
ORIG_AVAILABLE = "transcript" in raw.columns
rng_c = np.random.RandomState(123)
VOCAB = pd.Series(" ".join(M.text.sample(5000, random_state=0)).split()).value_counts(); VOCAB = VOCAB[VOCAB >= 5].index.tolist()
def corrupt(text, rng, p_drop=0.08, p_sub=0.06, p_loop=0.05):
    w = text.split()
    if len(w) < 6: return text
    if rng.rand() < p_loop:
        s = rng.randint(0, len(w) - 3); loop = w[s:s + 3] * rng.randint(8, 17); w = w[:s] + loop
    w = [x for x in w if rng.rand() > p_drop]
    w = [VOCAB[rng.randint(len(VOCAB))] if rng.rand() < p_sub else x for x in w]
    return " ".join(w) if w else text

m0, _ = SPL[0]; te_all = np.where(m0["test"] & (yh >= 0))[0]; te_sub = rng_c.choice(te_all, min(2500, len(te_all)), replace=False)
if ORIG_AVAILABLE:
    alt_texts = M.loc[te_sub, "transcript"].fillna("").astype(str).tolist(); print("using the REAL original Whisper transcripts")
else:
    alt_texts = [corrupt(t, rng_c) for t in M.loc[te_sub, "text"]]; print("no original transcript column: using simulated Whisper-style corruption")
for i in range(3): print("  clean  :", M.text[te_sub[i]][:90]); print("  altered:", alt_texts[i][:90])
cache_alt = WORK_DIR / "emb_alt_test.npz"
if cache_alt.exists() and len(np.load(cache_alt)["idx"]) == len(te_sub):
    ALT = {k: np.load(cache_alt)[k] for k in ("xlmr", "minilm")}
else:
    ALT = {"xlmr": embed_hf(alt_texts, "xlm-roberta-base", ("mean",))["mean"], "minilm": embed_hf(alt_texts, "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", ("mean",))["mean"]}
    np.savez(cache_alt, idx=te_sub, **ALT)
def cos(a, b, mu=0):
    # cosine after removing the training mean: raw XLM-R vectors share a huge common component, so raw cosine is ~1 for any pair
    a = a.astype(np.float32) - mu; b = b.astype(np.float32) - mu; return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-8)
rows = []
for tag, key in (("xlmr", "xlmr_mean"), ("minilm", "minilm_mean")):
    mu_tr = EMB[key][m0["train"]].astype(np.float32).mean(0); c = cos(EMB[key][te_sub], ALT[tag], mu_tr); X = EMB[key].astype(np.float32); Xs, sc = prep(X, m0["train"])
    tr = m0["train"] & (yh >= 0); va = m0["val"] & (yh >= 0)
    mdl = fit_mlp(Xs[tr], yh[tr], Xs[va], yh[va], 12, 0)
    Pc = predict_proba(mdl, Xs[te_sub]); Pa = predict_proba(mdl, sc.transform(ALT[tag].astype(np.float32)).astype(np.float32))
    truth = np.array(EMO12, dtype=object)[yh[te_sub]]
    fc = metrics(truth, np.array(EMO12, dtype=object)[Pc.argmax(1)], EMO12); fa = metrics(truth, np.array(EMO12, dtype=object)[Pa.argmax(1)], EMO12)
    rows.append({"encoder": key, "mean cosine(clean, altered)": round(float(c.mean()), 3), "p05 cosine": round(float(np.percentile(c, 5)), 3), "prediction flips %": round(100 * float((Pc.argmax(1) != Pa.argmax(1)).mean()), 1),
                 "macro-F1 clean": round(fc["macro_f1"], 3), "macro-F1 altered": round(fa["macro_f1"], 3), "UAR clean": round(fc["uar"], 3), "UAR altered": round(fa["uar"], 3)})
df_orig = pd.DataFrame(rows); print(df_orig.to_string(index=False))

# %% [markdown]
# ### 7.3 Visualising the embeddings with an autoencoder
# A fully-connected autoencoder (768 -> 256 -> 64 -> **2** -> 64 -> 256 -> 768) is trained on 20k standardised training clips; the 2-d code of 6000 test clips is plotted, coloured by human emotion and by genre. PCA with 2 components is shown as a linear reference.

# %%
class AE(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 2))
        self.dec = nn.Sequential(nn.Linear(2, 64), nn.GELU(), nn.Linear(64, 256), nn.GELU(), nn.Linear(256, d))
    def forward(self, x): z = self.enc(x); return self.dec(z), z

def train_ae(key="xlmr_mean", seed=0, epochs=25):
    set_seed(seed); m, _ = SPL[seed]; X = EMB[key].astype(np.float32); Xs, _ = prep(X, m["train"])
    tr = np.where(m["train"])[0]; tr = np.random.RandomState(seed).choice(tr, min(20000, len(tr)), replace=False)
    ae = AE(X.shape[1]).to(DEVICE); opt = torch.optim.Adam(ae.parameters(), 1e-3); Xt = torch.tensor(Xs[tr])
    for ep in range(epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 256):
            b = Xt[perm[i:i + 256]].to(DEVICE); rec, _ = ae(b); l = F.mse_loss(rec, b); opt.zero_grad(); l.backward(); opt.step()
    te = np.random.RandomState(seed).choice(np.where(m["test"] & (yh >= 0))[0], min(6000, int((m["test"] & (yh >= 0)).sum())), replace=False)
    with torch.no_grad(): rec, z = ae(torch.tensor(Xs[te]).to(DEVICE)); mse = F.mse_loss(rec, torch.tensor(Xs[te]).to(DEVICE)).item()
    pca = PCA(2).fit(Xs[tr]); zp = pca.transform(Xs[te]); mse_p = float(((pca.inverse_transform(zp) - Xs[te]) ** 2).mean())
    return te, z.cpu().numpy(), zp, mse, mse_p
te_v, Z_ae, Z_pca, mse_ae, mse_pca = train_ae()
print(f"reconstruction MSE (standardised units) 2-d AE = {mse_ae:.3f}, 2-d PCA = {mse_pca:.3f}")
TOP = ["neutral", "anger", "happy", "hopeful", "sad", "sarcastic", "contempt"]
def scatter(Z, name, ax_e, ax_g):
    hl = M.human.values[te_v]; gg = M.genre_ep.values[te_v]
    ax_e.scatter(*Z.T, s=2, c="lightgrey", alpha=.4, label="other")
    for e in TOP[1:]:
        s_ = hl == e; ax_e.scatter(Z[s_, 0], Z[s_, 1], s=3, alpha=.6, label=e)
    ax_e.set_title(f"{name}: coloured by emotion (neutral = grey)", fontsize=8); ax_e.legend(fontsize=5, markerscale=3)
    for g in ["Politics", "Business", "Showbiz", "Religious", "Social Cultural issues", "Health", "Crime"]:
        s_ = gg == g; ax_g.scatter(Z[s_, 0], Z[s_, 1], s=3, alpha=.5, label=g)
    ax_g.set_title(f"{name}: coloured by genre", fontsize=8); ax_g.legend(fontsize=5, markerscale=3)
fig, axs = plt.subplots(2, 2, figsize=(10, 8)); scatter(Z_ae, "Autoencoder 2-d code", axs[0, 0], axs[0, 1]); scatter(Z_pca, "PCA 2-d", axs[1, 0], axs[1, 1]); plt.tight_layout()
plt.savefig(OUT_DIR / "fig_embedding_ae_pca.png", dpi=150); plt.show()
# how much do emotions separate vs. genres in the 2-d AE space? mean 2-d centroid distance relative to within-class spread
def sep(Z, labels, names):
    cents = {n: Z[labels == n].mean(0) for n in names if (labels == n).sum() > 30}; spread = np.mean([Z[labels == n].std(0).mean() for n in cents])
    d = [np.linalg.norm(cents[a] - cents[b]) for a, b in itertools.combinations(cents, 2)]; return float(np.mean(d) / spread)
print("between-centroid distance / within-class spread (AE 2-d): emotion = %.2f, genre = %.2f" % (sep(Z_ae, M.human.values[te_v], EMO12), sep(Z_ae, M.genre_ep.values[te_v], GENRES13)))
