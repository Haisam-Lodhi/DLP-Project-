# Podcast emotion explorer (Streamlit)

Upload the CSV of a transcribed podcast episode (needs at least `start_s` and `transcript`) and get
a predicted emotion for every clip, a 5-minute-bin trend graph and a per-clip timeline.

Only code and trained weights are in this folder (`model/emotion_mlp.pt`). No data, audio or labels.
The text encoder (`xlm-roberta-base`, downloaded from Hugging Face at first start) is cached with `st.cache_resource`.

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Public link, option 1: Streamlit Community Cloud (free CPU)
1. Create a new GitHub repository and push **only this folder** (`app.py`, `requirements.txt`, `model/`).
2. Go to https://share.streamlit.io, "New app", pick the repository, main file `app.py`, deploy.
3. Put the resulting `https://<name>.streamlit.app` link in the report and the contribution statement.

## Public link, option 2: from Colab through a free tunnel
```
!pip -q install streamlit
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cloudflared && chmod +x cloudflared
# upload app.py, requirements.txt (not needed on Colab) and model/emotion_mlp.pt to /content/streamlit_app first
!streamlit run /content/streamlit_app/app.py --server.port 8501 --server.headless true &>/content/st.log &
!./cloudflared tunnel --url http://localhost:8501     # prints the public https://....trycloudflare.com link
```
