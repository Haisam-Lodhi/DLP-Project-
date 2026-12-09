# %% [markdown]
# ## 1. Data loading, cleaning and exploration
# The released data has one CSV per episode. Known issues that we handle explicitly:
# * Labels typed by hand: spelling variants (`sadness`, `happiness`) and out-of-vocabulary labels (`critcism`, `disapproval`, ...). Variants are mapped to the 12 allowed classes; anything else is set to missing and excluded from the human-label experiments (the rows stay in the Qwen-label experiments if Qwen labelled them).
# * Free-text genres (`news/political podcast`, `economics`, ...) are mapped to the 13 official genres by a documented table; unmappable episodes are excluded from genre experiments only.
# * Some clips have no transcript (dropped from every text experiment).
# * Two episodes were annotated by two students (`__2` files). The first file is the master copy, the second one is kept only to measure human agreement.
# * The released files only contain the corrected transcript (`human_transcript`); there is no original Whisper `transcript` column, so "original vs corrected" in Task 1 is studied with a controlled corruption proxy (see Task 1) and automatically uses the real original text if a `transcript` column is present.

# %%
EMO12 = ["sad", "happy", "disgust", "surprise", "fear", "anger", "contempt", "sarcastic", "neutral", "excited", "sympathetic", "hopeful"]
EMO12 = sorted(EMO12)
EMO7  = ["anger", "disgust", "fear", "happy", "neutral", "sad", "surprise"]      # Qwen label set (happiness->happy, sadness->sad)
GENRES13 = ["Sports", "Crime", "Politics", "Showbiz", "Religious", "Business", "Music", "Social Cultural issues",
            "Health", "Education", "Fitness", "Information Technology", "Traveling", "Food"]   # the brief says 13; its list names 14 items
EMO_FIX = {"sadness": "sad", "happiness": "happy", "disge:": "disgust"}
# Collapse of the 12 human classes onto Qwen's 7 (used only for the 12-vs-7 comparison)
TO7 = {"sad": "sad", "sympathetic": "sad", "happy": "happy", "excited": "happy", "hopeful": "happy", "disgust": "disgust",
       "contempt": "disgust", "sarcastic": "disgust", "surprise": "surprise", "fear": "fear", "anger": "anger", "neutral": "neutral"}

def norm_emotion(x):
    if not isinstance(x, str): return np.nan
    x = EMO_FIX.get(x.strip().lower(), x.strip().lower())
    return x if x in EMO12 else np.nan

def norm_qwen(x):
    if not isinstance(x, str): return np.nan
    x = EMO_FIX.get(x.strip().lower(), x.strip().lower())
    return x if x in EMO7 else np.nan

GENRE_MAP = {
    "politics": "Politics", "news/political podcast": "Politics", "political vlog": "Politics", "political and social commentary": "Politics",
    "current affairs": "Politics", "news & current affairs": "Politics", "news commentary (opening)": "Politics", "geopolitical": "Politics",
    "military": "Politics", "military history, defense analysis, or geopolitics": "Politics", "international alliance affairs": "Politics",
    "judiciary and courts": "Politics", "legal": "Politics",
    "business": "Business", "business & economy": "Business", "economics": "Business", "stock market and investing": "Business",
    "digital banking and fintech": "Business", "public finance, tax policy": "Business",
    "religious": "Religious", "religion": "Religious", "religious & spirtuality": "Religious",
    "social cultural issues": "Social Cultural issues", "social cultural issuses": "Social Cultural issues", "cultural issues": "Social Cultural issues",
    "society & culture": "Social Cultural issues", "social": "Social Cultural issues", "social issue": "Social Cultural issues",
    "social criticism": "Social Cultural issues", "astrology": "Social Cultural issues",
    "showbiz": "Showbiz", "media": "Showbiz", "crime": "Crime", "health": "Health", "sports": "Sports", "music": "Music",
    "education": "Education", "fitness": "Fitness", "food": "Food", "traveling": "Traveling", "information technology": "Information Technology",
}   # 'podcast', 'podcast intro', 'interview / talk show' carry no topic -> missing

def norm_genre(x):
    return GENRE_MAP.get(x.strip().lower(), np.nan) if isinstance(x, str) else np.nan

def load_all(data_dir):
    files = sorted(glob.glob(str(data_dir / "*.csv")))
    master, dups, seen = [], [], set()
    for f in files:
        d = pd.read_csv(f)
        d["file"] = os.path.basename(f)
        ep = d["episode"].iloc[0]
        (dups if ep in seen else master).append(d)
        seen.add(ep)
    return pd.concat(master, ignore_index=True), (pd.concat(dups, ignore_index=True) if dups else None)

raw, raw_dup = load_all(DATA_DIR)
print("files -> episodes:", raw.episode.nunique(), "| clips:", len(raw), "| second-annotator duplicates:", 0 if raw_dup is None else raw_dup.episode.nunique())

def clean(df):
    df = df.copy()
    df["start_s"] = pd.to_numeric(df["start_s"], errors="coerce")
    df = df[df["start_s"].notna()]                               # rows without a timestamp cannot be placed on the timeline
    df["human"] = df["human_label"].map(norm_emotion)
    df["qwen"] = df["llm_label"].map(norm_qwen)
    df["qwen12"] = df["qwen"]                                   # Qwen names already live inside the 12-class vocabulary except 'neutral' overlap
    df["text"] = df["human_transcript"].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    df["has_text"] = df["text"].str.len() >= 2
    df["genre_row"] = df["genre"].map(norm_genre)
    g = df.groupby("episode")["genre_row"].agg(lambda s: s.mode().iloc[0] if s.notna().any() else np.nan)
    df["genre_ep"] = df["episode"].map(g)
    df = df.sort_values(["episode", "start_s"]).reset_index(drop=True)
    df["clip_idx"] = df.groupby("episode").cumcount()
    df["n_clips"] = df.groupby("episode")["clip_idx"].transform("max") + 1
    df["start_min"] = df["start_s"] / 60.0
    df["bin5"] = (df["start_min"] // 5).astype(int)
    df["ep_id"] = df["episode"].str.extract(r"^(\d{4})")[0].astype(int)
    return df

M = clean(raw)
M_dup = clean(raw_dup) if raw_dup is not None else None
M_all = M.copy()
M = M[M.has_text].reset_index(drop=True)
print(f"clips with text: {len(M)} (dropped {len(M_all)-len(M)} without transcript)")
print("valid human label:", M.human.notna().sum(), "| valid Qwen label:", M.qwen.notna().sum())
print("episodes with a genre:", M.groupby('episode').genre_ep.first().notna().sum(), "of", M.episode.nunique())
EP = M.groupby("episode").agg(genre=("genre_ep", "first"), n=("clip_idx", "size"), minutes=("start_min", "max")).reset_index()
print(EP.genre.value_counts(dropna=False).to_string())

# %% [markdown]
# ### Class balance: Qwen vs human labels
# Qwen is heavily biased toward `neutral` (see below), which is exactly why we report macro-F1 and UAR instead of accuracy.

# %%
cnt = pd.DataFrame({"human": M.human.value_counts(), "qwen": M.qwen.value_counts()}).fillna(0).astype(int)
cnt["human_%"] = (100 * cnt.human / cnt.human.sum()).round(1); cnt["qwen_%"] = (100 * cnt.qwen / cnt.qwen.sum()).round(1)
print(cnt.sort_values("human", ascending=False).to_string())
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
order = cnt.sort_values("human", ascending=False).index
ax[0].bar(np.arange(len(order)) - .2, cnt.loc[order, "human_%"], .4, label="human"); ax[0].bar(np.arange(len(order)) + .2, cnt.loc[order, "qwen_%"], .4, label="Qwen")
ax[0].set_xticks(range(len(order))); ax[0].set_xticklabels(order, rotation=60, ha="right"); ax[0].set_ylabel("% of clips"); ax[0].legend(); ax[0].set_title("Emotion distribution")
gc = EP.genre.value_counts(); ax[1].barh(gc.index[::-1], gc.values[::-1]); ax[1].set_title("Episodes per genre"); plt.tight_layout()
plt.savefig(OUT_DIR / "fig_class_balance.png", dpi=160); plt.show()
# human vs second human annotator (the two duplicated episodes) -> inter-annotator agreement
if M_dup is not None:
    j = M[M.episode.isin(M_dup.episode.unique())].merge(M_dup[["episode", "segment_id", "human"]], on=["episode", "segment_id"], suffixes=("", "_2")).dropna(subset=["human", "human_2"])
    print(f"Doubly annotated episodes ({len(j)} clips; the second file is an exact copy when kappa = 1.0): kappa = {cohen_kappa_score(j.human, j.human_2):.3f}, raw agreement = {(j.human == j.human_2).mean():.3f}")
