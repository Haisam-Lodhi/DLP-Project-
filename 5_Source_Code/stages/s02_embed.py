# %% [markdown]
# ## 2. Text embeddings (Task 1, part 1)
# Three frozen encoders, all base-size or smaller, run in half precision on GPU and cached to disk:
# * **XLM-RoBERTa base** (`xlm-roberta-base`, 278M parameters, 768-d). Two pooling strategies are stored: mean over tokens (mask-aware) and the `<s>` (CLS) token.
# * **Multilingual MiniLM** (`paraphrase-multilingual-MiniLM-L12-v2`, 118M parameters, 384-d), a sentence-level encoder trained for semantic similarity.
# * **Word2Vec** (skip-gram trained on the training corpus itself, 200-d, mean of word vectors with SIF-style weighting), used only when `gensim` is installed (always on Colab).
# Only the corrected transcript (`human_transcript`) exists in the released files, so it is the text we embed.

# %%
from transformers import AutoTokenizer, AutoModel

def embed_hf(texts, name, pooling=("mean", "cls"), max_len=160, bs=64):
    tok = AutoTokenizer.from_pretrained(name)
    mdl = AutoModel.from_pretrained(name).to(DEVICE).eval()
    if DEVICE == "cuda": mdl.half()
    order = np.argsort([len(t) for t in texts])              # length-sorted batches: far less padding
    out = {p: np.zeros((len(texts), mdl.config.hidden_size), dtype=np.float16) for p in pooling}
    t0 = time.time()
    with torch.inference_mode():
        for i in range(0, len(texts), bs):
            idx = order[i:i + bs]
            enc = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(DEVICE)
            h = mdl(**enc).last_hidden_state.float()
            m = enc["attention_mask"].unsqueeze(-1).float()
            if "mean" in pooling: out["mean"][idx] = ((h * m).sum(1) / m.sum(1)).cpu().numpy().astype(np.float16)
            if "cls" in pooling:  out["cls"][idx] = h[:, 0].cpu().numpy().astype(np.float16)
            if (i // bs) % 100 == 0: print(f"  {name}: {i}/{len(texts)}  {time.time()-t0:.0f}s", flush=True)
    return out

def cache_path(tag): return WORK_DIR / f"emb_{tag}.npy"
TEXTS = M["text"].tolist()
EMB = {}
for tag, name, pools in [("xlmr", "xlm-roberta-base", ("mean", "cls")), ("minilm", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", ("mean",))]:
    if all(cache_path(f"{tag}_{p}").exists() and np.load(cache_path(f"{tag}_{p}"), mmap_mode="r").shape[0] == len(M) for p in pools):
        for p in pools: EMB[f"{tag}_{p}"] = np.load(cache_path(f"{tag}_{p}"))
    else:
        r = embed_hf(TEXTS, name, pools)
        for p in pools:
            np.save(cache_path(f"{tag}_{p}"), r[p]); EMB[f"{tag}_{p}"] = r[p]
    print(tag, {k: v.shape for k, v in EMB.items() if k.startswith(tag)})

# %% [markdown]
# Word2Vec baseline encoder (skip-gram trained on the clip text; a classical static encoder for comparison).

# %%
try:
    from gensim.models import Word2Vec
    HAVE_W2V = True
except Exception:
    HAVE_W2V = False; print("gensim not installed -> Word2Vec encoder skipped (it is installed automatically on Colab)")

def embed_w2v(texts, seed=0, dim=200):
    toks = [t.split() for t in texts]
    w2v = Word2Vec(toks, vector_size=dim, window=5, min_count=3, sg=1, workers=os.cpu_count() or 2, epochs=8, seed=seed)
    freq = collections.Counter(w for s in toks for w in s); tot = sum(freq.values()); a = 1e-3
    out = np.zeros((len(toks), dim), dtype=np.float32)
    for i, s in enumerate(toks):
        v = [w2v.wv[w] * (a / (a + freq[w] / tot)) for w in s if w in w2v.wv]
        if v: out[i] = np.mean(v, 0)
    return out.astype(np.float16)

if cache_path("w2v_mean").exists() and np.load(cache_path("w2v_mean"), mmap_mode="r").shape[0] == len(M):
    EMB["w2v_mean"] = np.load(cache_path("w2v_mean"))               # cached (possibly produced on Colab)
elif HAVE_W2V:
    EMB["w2v_mean"] = embed_w2v(TEXTS); np.save(cache_path("w2v_mean"), EMB["w2v_mean"])
if "w2v_mean" in EMB: print("w2v", EMB["w2v_mean"].shape)
print("available embeddings:", list(EMB))
