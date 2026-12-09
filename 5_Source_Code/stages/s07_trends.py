# %% [markdown]
# ## 6. Task 4: Emotion trends over time, by genre
# Each clip is placed on the episode timeline with `start_s` (minutes from the start). For every episode we compute the share of each emotion in each 5-minute bin; genres are then summarised by the mean over episodes with a 95% bootstrap confidence interval over *episodes* (the unit of independence). The analysis is run twice: with Qwen labels and with human labels. Only the first 60 minutes (12 bins) are shown; bins reached by fewer than 3 episodes of a genre are dropped.

# %%
NB = 12
def share_tensor(label_col, classes):
    """episodes x bins x emotions array of within-bin shares (NaN where an episode has no clip in that bin)"""
    eps = EP.episode.tolist(); T = np.full((len(eps), NB, len(classes)), np.nan)
    ci = {c: i for i, c in enumerate(classes)}; ei = {e: i for i, e in enumerate(eps)}
    d = M[M[label_col].notna() & (M.bin5 < NB)]
    cnt = d.groupby(["episode", "bin5", label_col]).size().unstack(label_col).reindex(columns=classes).fillna(0)
    tot = cnt.sum(1)
    for (e, b), row in cnt.iterrows(): T[ei[e], b] = row.values / tot[(e, b)]
    return T

TR = {"human": share_tensor("human", EMO12), "qwen": share_tensor("qwen", EMO7)}
CL = {"human": EMO12, "qwen": EMO7}
ep_genre = EP.genre.values
TREND_GENRES = [g for g in GENRES13 if (ep_genre == g).sum() >= 3]; print("genres with >=3 episodes (plotted):", {g: int((ep_genre == g).sum()) for g in TREND_GENRES})
TEST_GENRES = [g for g in GENRES13 if (ep_genre == g).sum() >= 5]; print("genres with >=5 episodes (tested):", TEST_GENRES)

def boot_ci(X, n_boot=300, seed=0):
    """mean and 95% bootstrap CI over episodes for each (bin, emotion); X episodes x bins x emotions, NaN allowed"""
    rng = np.random.RandomState(seed); n = len(X); mean = np.nanmean(X, 0)
    bm = np.stack([np.nanmean(X[rng.randint(0, n, n)], 0) for _ in range(n_boot)])
    lo, hi = np.nanpercentile(bm, 2.5, 0), np.nanpercentile(bm, 97.5, 0)
    nobs = (~np.isnan(X)).sum(0); mean = np.where(nobs >= 3, mean, np.nan)
    return mean, lo, hi

SHOW = {"human": ["neutral", "anger", "happy", "hopeful", "sad", "sarcastic"], "qwen": ["neutral", "anger", "happy", "sad", "surprise", "fear"]}
def plot_trends(src):
    ng = len(TREND_GENRES); cols = 3; rows = math.ceil(ng / cols)
    fig, axs = plt.subplots(rows, cols, figsize=(11.5, 2.6 * rows), sharex=True); axs = np.array(axs).ravel()
    for ax, g in zip(axs, TREND_GENRES):
        X = TR[src][ep_genre == g]
        mean, lo, hi = boot_ci(X)
        for emo in SHOW[src]:
            k = CL[src].index(emo); x = np.arange(NB) * 5 + 2.5
            ax.plot(x, mean[:, k], label=emo, lw=1.5); ax.fill_between(x, lo[:, k], hi[:, k], alpha=.15)
        ax.set_title(f"{g} (n={len(X)})", fontsize=9); ax.set_ylim(0, 1 if src == "qwen" else 0.9)
    for ax in axs[len(TREND_GENRES):]: ax.axis("off")
    axs[0].legend(fontsize=6, ncol=2); fig.supxlabel("minutes from episode start (5-min bins)"); fig.supylabel("share of clips")
    fig.suptitle(f"Emotion trends by genre, {src} labels (mean, 95% bootstrap CI over episodes)", fontsize=10); plt.tight_layout()
    plt.savefig(OUT_DIR / f"fig_trends_{src}.png", dpi=150); plt.show()
plot_trends("human"); plot_trends("qwen")

# %% [markdown]
# ### Overall shape of the trends
# Non-neutral share per bin, and a per-genre linear slope across the first hour (with bootstrap CI over episodes).

# %%
def nonneutral_curve(src):
    k = CL[src].index("neutral"); return 1 - TR[src][:, :, k]          # episodes x bins
slope_rows = []
for src in ("human", "qwen"):
    NN = nonneutral_curve(src)
    for g in TREND_GENRES:
        X = NN[ep_genre == g]; x = np.arange(NB) * 5 + 2.5
        sl = []
        for e in X:
            ok = ~np.isnan(e)
            if ok.sum() >= 4: sl.append(np.polyfit(x[ok], e[ok], 1)[0] * 60)       # change of non-neutral share per hour
        sl = np.array(sl); rng = np.random.RandomState(0)
        bs = [rng.choice(sl, len(sl)).mean() for _ in range(500)]
        slope_rows.append({"labels": src, "genre": g, "episodes": len(sl), "mean non-neutral share": round(float(np.nanmean(X)), 3), "slope per hour": round(sl.mean(), 3), "95% CI": f"[{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]"})
df_slope = pd.DataFrame(slope_rows); print(df_slope.to_string(index=False))

# %% [markdown]
# ### Emotion-transition matrices per genre
# `P[A, B]` = probability that the next clip has emotion B given that the current one has emotion A, counted inside each episode only.

# %%
def transition(genre, src):
    cls = CL[src]; idx = {c: i for i, c in enumerate(cls)}; C = np.zeros((len(cls), len(cls)))
    lab = M[M.episode.map(EP_GENRE) == genre]
    for _, d in lab.groupby("episode"):
        l = d.sort_values("start_s")[src].values
        for a, b in zip(l[:-1], l[1:]):
            if isinstance(a, str) and isinstance(b, str): C[idx[a], idx[b]] += 1
    return C, C / np.maximum(C.sum(1, keepdims=True), 1)
TRANS = {(g, s): transition(g, s) for g in TREND_GENRES for s in ("human", "qwen")}
for src in ("human", "qwen"):
    cols = 3; rows = math.ceil(len(TREND_GENRES) / cols); cls = CL[src]
    fig, axs = plt.subplots(rows, cols, figsize=(12, 3.6 * rows)); axs = np.array(axs).ravel()
    for ax, g in zip(axs, TREND_GENRES):
        P = TRANS[(g, src)][1]; ax.imshow(P, cmap="magma_r", vmin=0, vmax=1); ax.set_title(f"{g}", fontsize=9)
        ax.set_xticks(range(len(cls))); ax.set_yticks(range(len(cls))); ax.set_xticklabels(cls, rotation=90, fontsize=6); ax.set_yticklabels(cls, fontsize=6)
    for ax in axs[len(TREND_GENRES):]: ax.axis("off")
    fig.suptitle(f"Emotion transition matrices (row = current clip, column = next clip), {src} labels", fontsize=10); plt.tight_layout()
    plt.savefig(OUT_DIR / f"fig_transitions_{src}.png", dpi=140); plt.show()
# off-diagonal structure: most likely changes of emotion
for src in ("human", "qwen"):
    cls = CL[src]; tot = sum(TRANS[(g, src)][0] for g in TREND_GENRES); P = tot / np.maximum(tot.sum(1, keepdims=True), 1)
    print(f"\n[{src}] self-transition probability per emotion:", {c: round(float(P[i, i]), 2) for i, c in enumerate(cls)})
    off = sorted([(P[i, j], cls[i], cls[j]) for i in range(len(cls)) for j in range(len(cls)) if i != j and cls[i] != "neutral" and tot[i].sum() > 100], reverse=True)[:5]
    print(f"[{src}] strongest switches between two different emotions (P, from -> to):", [(round(float(p), 2), a, b) for p, a, b in off])

# %% [markdown]
# ### Do genres differ in their trends? Permutation test
# **Statistic:** the Euclidean distance between the mean trend surfaces (bins x emotions) of two genres. **Null:** genre labels carry no information, so we shuffle the genre labels of the *episodes* (not clips) 1000 times and recompute the distance. p-values are Holm-corrected over all genre pairs with at least 5 episodes. An omnibus test (weighted between-genre dispersion) answers "do at least two genres differ?".

# %%
def perm_tests(src, n_perm=1000, seed=0):
    if QUICK: n_perm = 30
    X = TR[src][np.isin(ep_genre, TEST_GENRES)]; gen = ep_genre[np.isin(ep_genre, TEST_GENRES)]
    V = np.nan_to_num(X); C = (~np.isnan(X)).astype(float)
    def mean_of(idx): return V[idx].sum(0) / np.maximum(C[idx].sum(0), 1)
    def dist(ia, ib): return float(np.sqrt(((mean_of(ia) - mean_of(ib)) ** 2).sum()))
    def omnibus(labels):
        gm = V.sum(0) / np.maximum(C.sum(0), 1); s = 0
        for g in TEST_GENRES:
            idx = np.where(labels == g)[0]; s += len(idx) * ((mean_of(idx) - gm) ** 2).sum()
        return s / len(labels)
    rng = np.random.RandomState(seed); pairs = list(itertools.combinations(TEST_GENRES, 2)); obs = {}; cnt = {p: 0 for p in pairs}
    for a, b in pairs: obs[(a, b)] = dist(np.where(gen == a)[0], np.where(gen == b)[0])
    obs_om = omnibus(gen); cnt_om = 0
    for _ in range(n_perm):
        pg = rng.permutation(gen)
        for a, b in pairs:
            if dist(np.where(pg == a)[0], np.where(pg == b)[0]) >= obs[(a, b)]: cnt[(a, b)] += 1
        if omnibus(pg) >= obs_om: cnt_om += 1
    p = np.array([(cnt[q] + 1) / (n_perm + 1) for q in pairs]); order = np.argsort(p); m = len(p); holm = np.empty(m); run = 0
    for rank, i in enumerate(order): run = max(run, min(1.0, p[i] * (m - rank))); holm[i] = run
    df = pd.DataFrame({"genre A": [q[0] for q in pairs], "genre B": [q[1] for q in pairs], "distance": [obs[q] for q in pairs], "p": p, "p_holm": holm})
    return df, (cnt_om + 1) / (n_perm + 1)
t0 = time.time(); PERM = {}
for src in ("human", "qwen"):
    PERM[src] = perm_tests(src); print(f"[{src}] omnibus permutation p = {PERM[src][1]:.4f};  significant pairs (Holm p<0.05): {(PERM[src][0].p_holm < .05).sum()} of {len(PERM[src][0])}")
print(f"({time.time()-t0:.0f}s)")
cmp_ = PERM["human"][0].merge(PERM["qwen"][0], on=["genre A", "genre B"], suffixes=("_human", "_qwen"))
cmp_["agree"] = (cmp_.p_holm_human < .05) == (cmp_.p_holm_qwen < .05)
print(cmp_.round(4).sort_values("p_holm_human").to_string(index=False))
print("pairs where Qwen-based and human-based conclusions DISAGREE:\n", cmp_[~cmp_.agree][["genre A", "genre B", "p_holm_human", "p_holm_qwen"]].round(4).to_string(index=False))

# %% [markdown]
# ### Where do Qwen-based and human-based trends disagree?
# Compare, per genre, the average neutral share and the correlation between the two non-neutral-share curves over time.
# %%
rows = []
for g in TREND_GENRES:
    h = np.nanmean(nonneutral_curve("human")[ep_genre == g], 0); q = np.nanmean(nonneutral_curve("qwen")[ep_genre == g], 0); ok = ~np.isnan(h) & ~np.isnan(q)
    rows.append({"genre": g, "human non-neutral": round(float(np.nanmean(h)), 3), "Qwen non-neutral": round(float(np.nanmean(q)), 3),
                 "curve correlation (time)": round(float(np.corrcoef(h[ok], q[ok])[0, 1]), 2) if ok.sum() > 3 else np.nan})
df_dis = pd.DataFrame(rows); print(df_dis.to_string(index=False))
# the human-only emotions Qwen cannot express
miss = [e for e in EMO12 if e not in EMO7]
print("share of clips with emotions that Qwen can never output:", round(float(M.human.isin(miss).mean()), 3), "->", miss)
