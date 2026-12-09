# %% [markdown]
# ## 3. Core utilities: episode-independent splits, metrics, models
# * **Split by episode, never by clip.** For every seed we draw a new genre-stratified split of *episodes* (about 70 / 10 / 20 % train / val / test). Clips of one episode are never shared between sets, so the reported mean and std over the 3 seeds include split variance as well as initialisation variance.
# * **Ground truth is always the human label** of the held-out test episodes, also for models trained on Qwen labels.
# * **Metrics:** macro-F1 and unweighted average recall (UAR). Accuracy is printed only as a reminder of how misleading it is.

# %%
EP_LIST = EP.episode.tolist()
EP_GENRE = dict(zip(EP.episode, EP.genre))
ep_of = M["episode"].to_numpy(dtype=object)

def make_split(seed, test_frac=0.2, val_frac=0.1):
    """Genre-stratified split of episodes -> dict episode -> 'train'|'val'|'test'."""
    rng = np.random.RandomState(1000 + seed)
    part = {}
    groups = collections.defaultdict(list)
    for e in EP_LIST: groups[EP_GENRE[e] if isinstance(EP_GENRE[e], str) else "unknown"].append(e)
    for g, eps in groups.items():
        eps = list(eps); rng.shuffle(eps); n = len(eps)
        nt = int(round(test_frac * n)) if n >= 3 else 0
        nv = int(round(val_frac * n)) if n >= 5 else 0
        if n >= 3 and nt == 0: nt = 1
        for i, e in enumerate(eps):
            part[e] = "test" if i < nt else ("val" if i < nt + nv else "train")
    return part

def split_masks(seed):
    part = make_split(seed)
    role = np.array([part[e] for e in ep_of])
    return {k: role == k for k in ("train", "val", "test")}, part

SPL = {s: split_masks(s) for s in SEEDS}
for s in SEEDS:
    m, part = SPL[s]
    assert not (set(M.episode[m["train"]]) & set(M.episode[m["test"]])), "episode leakage!"
    print(f"seed {s}: clips train/val/test = {m['train'].sum()}/{m['val'].sum()}/{m['test'].sum()} | test episodes = {sum(v=='test' for v in part.values())}")

# %%
H_IDX = {e: i for i, e in enumerate(EMO12)}; Q_IDX = {e: i for i, e in enumerate(EMO7)}
yh = np.array([H_IDX.get(x, -1) for x in M.human]); yq = np.array([Q_IDX.get(x, -1) for x in M.qwen])
y7h = np.array([Q_IDX.get(TO7.get(x), -1) if isinstance(x, str) else -1 for x in M.human])     # human labels collapsed to Qwen's 7 classes

def feats(keys):
    return np.concatenate([EMB[k].astype(np.float32) for k in keys], 1)

def to7(arr): return np.array([TO7.get(a, a) for a in arr], dtype=object)

def metrics(y_true, y_pred, labels):
    """macro-F1 over `labels`, UAR (macro recall over classes that occur in y_true), accuracy."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    present = [l for l in labels if (y_true == l).any()]
    return dict(macro_f1=f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
                uar=recall_score(y_true, y_pred, labels=present, average="macro", zero_division=0),
                acc=accuracy_score(y_true, y_pred))

def agg(rows, key=None):
    """mean +- std over seeds for a list of metric dicts"""
    df = pd.DataFrame(rows)
    return {c: (df[c].mean(), df[c].std(ddof=0)) for c in df.columns}

def fmt(ms): return f"{ms[0]:.3f} ± {ms[1]:.3f}"

class MLP(nn.Module):
    def __init__(self, d_in, n_out, hidden=512, drop=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(0.1), nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden // 2, n_out))
    def forward(self, x): return self.net(x)

def focal_loss(logits, target, gamma=2.0, weight=None):
    """Focal loss written from scratch: FL = -(1-p_t)^gamma * log p_t  (optionally class-weighted)."""
    logp = F.log_softmax(logits, -1)
    logpt = logp.gather(1, target[:, None]).squeeze(1)
    loss = -((1 - logpt.exp()) ** gamma) * logpt
    if weight is not None: loss = loss * weight[target]
    return loss.mean()

def balanced_sampler_weights(y, power=0.5):
    """Class-balanced sampler written from scratch: p(i) proportional to count[y_i]^(-power). power=1 -> fully balanced."""
    cnt = np.bincount(y, minlength=y.max() + 1).astype(float)
    w = cnt[y] ** (-power)
    return w / w.sum()

def fit_mlp(Xtr, ytr, Xva, yva, n_cls, seed, loss="ce", sampler=False, epochs=20, lr=1e-3, wd=1e-2, bs=512, hidden=512,
            label_fn=None, forward_T=None, verbose=False):
    """Train the PyTorch MLP. Model selection = best validation macro-F1 on the SAME label type used for training.
    loss: 'ce' | 'wce' (inverse-frequency weights) | 'focal'. sampler: class-balanced sampler. forward_T: noise-transition matrix for forward loss correction."""
    if QUICK: epochs = min(epochs, 2)
    set_seed(seed)
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32); ytr_t = torch.tensor(ytr, dtype=torch.long)
    Xva_t = torch.tensor(Xva, dtype=torch.float32)
    model = MLP(Xtr.shape[1], n_cls, hidden).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * math.ceil(len(Xtr) / bs))
    cnt = np.bincount(ytr, minlength=n_cls).astype(float)
    cw = torch.tensor((cnt.sum() / (n_cls * np.maximum(cnt, 1))) ** 0.5, dtype=torch.float32, device=DEVICE)   # sqrt-inverse-frequency
    sw = balanced_sampler_weights(ytr) if sampler else None
    T = None if forward_T is None else torch.tensor(forward_T, dtype=torch.float32, device=DEVICE)
    best, best_state = -1, None
    for ep in range(epochs):
        model.train()
        idx = np.random.choice(len(Xtr), len(Xtr), p=sw) if sampler else np.random.permutation(len(Xtr))
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]
            xb, yb = Xtr_t[b].to(DEVICE), ytr_t[b].to(DEVICE)
            lg = model(xb)
            if T is not None:                       # forward correction: p(noisy y | x) = T^T p(clean y | x)
                pn = (F.softmax(lg, -1) @ T).clamp_min(1e-8); l = F.nll_loss(pn.log(), yb)
            elif loss == "focal": l = focal_loss(lg, yb, 2.0, cw if sampler is False else None)
            elif loss == "wce":   l = F.cross_entropy(lg, yb, weight=cw)
            else:                 l = F.cross_entropy(lg, yb)
            opt.zero_grad(); l.backward(); opt.step(); sched.step()
        model.eval()
        with torch.no_grad(): pv = model(Xva_t.to(DEVICE)).argmax(1).cpu().numpy()
        f = f1_score(yva, pv, average="macro", zero_division=0)
        if f > best: best, best_state = f, {k: v.detach().clone() for k, v in model.state_dict().items()}
        if verbose: print(ep, round(float(l), 4), round(f, 4))
    model.load_state_dict(best_state); model.eval()
    return model

def predict_proba(model, X, bs=4096):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(F.softmax(model(torch.tensor(X[i:i + bs], dtype=torch.float32, device=DEVICE)), -1).cpu().numpy())
    return np.concatenate(out)

def fit_lr(Xtr, ytr, seed, C=0.5, max_iter=60):
    clf = LogisticRegression(C=C, max_iter=10 if QUICK else max_iter, random_state=seed)
    return clf.fit(Xtr, ytr)

def prep(feat, mask_tr):
    """standardise with train statistics only"""
    sc = StandardScaler().fit(feat[mask_tr].astype(np.float32))
    return sc.transform(feat.astype(np.float32)).astype(np.float32), sc
