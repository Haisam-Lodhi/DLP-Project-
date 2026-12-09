"""Podcast emotion Streamlit app.

Upload the CSV of a transcribed podcast episode (columns `start_s` and `transcript`); the app predicts one of 12 emotions for every clip
with a frozen multilingual text encoder + a trained PyTorch MLP, and shows the emotion trend (share per 5-minute bin) and a per-clip timeline.
Only code and trained weights live in this repository: no data, audio or labels.
"""
import io, os, time
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

HERE = Path(__file__).parent
CKPT = HERE / "model" / "emotion_mlp.pt"
ENCODERS = {"xlmr": "xlm-roberta-base", "minilm": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"}
REQUIRED = ["start_s", "transcript"]
BIN_MIN = 5
EMO_COLORS = {"neutral": "#9aa0a6", "anger": "#d93025", "happy": "#fbbc04", "hopeful": "#34a853", "sad": "#4285f4", "sarcastic": "#a142f4",
              "contempt": "#795548", "excited": "#ff6d01", "surprise": "#00acc1", "sympathetic": "#f48fb1", "disgust": "#556b2f", "fear": "#263238"}

torch.set_num_threads(max(1, os.cpu_count() or 2))


class MLP(nn.Module):                      # identical to the training notebook
    def __init__(self, d_in, n_out, hidden=512, drop=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(0.1), nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden // 2, n_out))

    def forward(self, x):
        return self.net(x)


@st.cache_resource(show_spinner="Loading model (once)...")
def load_everything():
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    d_in = len(ck["mean"])
    clf = MLP(d_in, len(ck["classes"]), ck["hidden"]); clf.load_state_dict(ck["state_dict"]); clf.eval()
    needed = sorted({k.split("_")[0] for k in ck["keys"]})
    enc = {}
    for n in needed:
        tok = AutoTokenizer.from_pretrained(ENCODERS[n]); mdl = AutoModel.from_pretrained(ENCODERS[n]).eval(); enc[n] = (tok, mdl)
    return ck, clf, enc


def embed(texts, ck, enc, progress=None, bs=32):
    """same pooling as in training: mask-aware mean, or the first (<s>) token; sorted by length to avoid padding"""
    order = np.argsort([len(t) for t in texts]); feats = []
    for key in ck["keys"]:
        name, pool = key.split("_"); tok, mdl = enc[name]; out = np.zeros((len(texts), mdl.config.hidden_size), np.float32)
        for i in range(0, len(texts), bs):
            idx = order[i:i + bs]
            batch = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=160, return_tensors="pt")
            with torch.inference_mode():
                h = mdl(**batch).last_hidden_state
            m = batch["attention_mask"].unsqueeze(-1).float()
            out[idx] = ((h * m).sum(1) / m.sum(1)).numpy() if pool == "mean" else h[:, 0].numpy()
            if progress is not None: progress(min(1.0, (i + bs) / len(texts)))
        feats.append(out)
    return np.concatenate(feats, 1)


def validate(df):
    """returns (clean dataframe, list of error strings)"""
    errs = []
    if "transcript" not in df.columns and "human_transcript" in df.columns:
        df = df.rename(columns={"human_transcript": "transcript"})
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        return df, [f"Missing required column(s): {', '.join(missing)}. The CSV must contain at least `start_s` and `transcript` (found: {', '.join(map(str, df.columns[:12]))})."]
    df = df.copy(); df["start_s"] = pd.to_numeric(df["start_s"], errors="coerce")
    bad_t = df["start_s"].isna().sum()
    if bad_t == len(df): return df, ["Column `start_s` has no numeric values (seconds from the start of the episode are expected)."]
    df = df[df["start_s"].notna()]
    df["transcript"] = df["transcript"].fillna("").astype(str)
    if (df["transcript"].str.strip().str.len() < 2).all(): return df, ["Column `transcript` is empty."]
    if bad_t: st.warning(f"{bad_t} row(s) without a numeric `start_s` were ignored.")
    return df.sort_values("start_s").reset_index(drop=True), []


def predict(df, ck, clf, enc, progress):
    texts = df["transcript"].tolist(); X = embed(texts, ck, enc, progress)
    X = (X - ck["mean"]) / ck["scale"]
    with torch.inference_mode():
        P = F.softmax(clf(torch.tensor(X, dtype=torch.float32)), -1).numpy()
    out = df.copy(); out["minute"] = (out["start_s"] / 60).round(2)
    out["predicted_emotion"] = np.array(ck["classes"])[P.argmax(1)]; out["confidence"] = P.max(1).round(3)
    top2 = np.argsort(-P, 1)[:, :2]; out["second_choice"] = np.array(ck["classes"])[top2[:, 1]]
    out["time_bin_5min"] = (out["start_s"] // (BIN_MIN * 60)).astype(int) * BIN_MIN
    return out


def main():
    st.set_page_config(page_title="Podcast emotion explorer", layout="wide")
    st.title("Podcast emotion explorer")
    st.caption("Upload a transcribed podcast episode (CSV with `start_s` and `transcript`). A frozen multilingual encoder + a PyTorch MLP predicts one of 12 emotions per clip.")
    with st.sidebar:
        st.header("Input")
        up = st.file_uploader("Episode CSV", type=["csv"])
        st.markdown("**Required columns:** `start_s` (seconds from the start of the episode), `transcript` (Urdu text of the clip).")
        st.markdown("The uploaded file is processed in memory and never stored.")
    demo = os.environ.get("APP_DEMO_CSV")        # developer hook used to produce the report screenshot; not set in deployment
    if up is None and not (demo and Path(demo).exists()):
        st.info("Waiting for a CSV file in the sidebar."); return
    try:
        raw = pd.read_csv(up if up is not None else demo)
    except Exception as e:
        st.error(f"Could not read the file as CSV: {e}"); return
    df, errs = validate(raw)
    if errs:
        for e in errs: st.error(e)
        return
    ck, clf, enc = load_everything()
    bar = st.progress(0.0, text="Embedding clips..."); t0 = time.time()
    res = predict(df, ck, clf, enc, lambda f: bar.progress(f, text=f"Embedding clips... {int(f * 100)}%"))
    bar.progress(1.0, text=f"Done: {len(res)} clips in {time.time() - t0:.1f} s")

    c1, c2, c3 = st.columns(3)
    c1.metric("Clips", len(res)); c2.metric("Episode length (min)", f"{res['start_s'].max() / 60:.0f}")
    c3.metric("Most frequent emotion", res["predicted_emotion"].value_counts().idxmax())

    st.subheader("Predicted emotion per clip")
    show_cols = [c for c in ["segment_id", "speaker", "start_s", "minute", "transcript", "predicted_emotion", "confidence", "second_choice"] if c in res.columns]
    st.dataframe(res[show_cols], width="stretch", height=300)
    st.download_button("Download predictions (CSV)", res.drop(columns=["time_bin_5min"]).to_csv(index=False).encode("utf-8-sig"), "emotion_predictions.csv", "text/csv")

    st.subheader("Emotion trend: share of each emotion in every 5-minute bin")
    share = res.groupby(["time_bin_5min", "predicted_emotion"]).size().rename("n")
    full = pd.MultiIndex.from_product([sorted(res["time_bin_5min"].unique()), sorted(res["predicted_emotion"].unique())], names=share.index.names)
    share = share.reindex(full, fill_value=0).reset_index()          # an emotion absent from a bin has share 0 (no gaps in the chart)
    share["share"] = share["n"] / share.groupby("time_bin_5min")["n"].transform("sum")
    share["bin"] = share["time_bin_5min"].astype(str) + "-" + (share["time_bin_5min"] + BIN_MIN).astype(str) + " min"
    dom = list(EMO_COLORS)
    chart = alt.Chart(share).mark_area(opacity=.85).encode(
        x=alt.X("time_bin_5min:Q", title="minutes from start (5-min bins)"), y=alt.Y("share:Q", stack="normalize", title="share of clips"),
        color=alt.Color("predicted_emotion:N", scale=alt.Scale(domain=dom, range=[EMO_COLORS[d] for d in dom])),
        tooltip=["bin", "predicted_emotion", alt.Tooltip("share:Q", format=".0%"), "n"]).properties(height=300)
    st.altair_chart(chart, width="stretch")
    nn_ = share[share.predicted_emotion != "neutral"]
    st.caption("Lines: share of selected non-neutral emotions per bin.")
    lines = alt.Chart(nn_[nn_.predicted_emotion.isin(res["predicted_emotion"].value_counts().drop("neutral", errors="ignore").head(5).index)]).mark_line(point=True).encode(
        x="time_bin_5min:Q", y=alt.Y("share:Q", axis=alt.Axis(format="%")), color=alt.Color("predicted_emotion:N", scale=alt.Scale(domain=dom, range=[EMO_COLORS[d] for d in dom])),
        tooltip=["bin", "predicted_emotion", alt.Tooltip("share:Q", format=".0%")]).properties(height=240)
    st.altair_chart(lines, width="stretch")

    st.subheader("Per-clip emotion timeline")
    tl = alt.Chart(res).mark_circle(size=70).encode(
        x=alt.X("minute:Q", title="minutes from start"), y=alt.Y("predicted_emotion:N", sort=dom, title=None),
        color=alt.Color("predicted_emotion:N", scale=alt.Scale(domain=dom, range=[EMO_COLORS[d] for d in dom]), legend=None),
        opacity=alt.Opacity("confidence:Q", scale=alt.Scale(domain=[0, 1], range=[.3, 1]), legend=alt.Legend(title="confidence")),
        tooltip=["minute", "predicted_emotion", "confidence", "second_choice", "transcript"]).properties(height=320)
    st.altair_chart(tl, width="stretch")


main()
