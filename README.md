# Game State Vision

Upload a sports image → fastai model predicts the sport (100 classes: `air hockey` → `wingsuit flying`). Model hosted on Hugging Face, app deployed on Streamlit Community Cloud.

Repo: `pmayur/game-state-vision` · HF model: `mayurgp/sports-classifier` / `sports_classifier.pkl` (fastai Learner export 47M, Picklescan `Unsafe` is expected for pickle — use trusted source only).

## Run Locally

```bash
cd ~/Code/streamlit-colab-app
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Convert a Notebook

Put your notebook in this folder, then run:

```bash
jupyter nbconvert --to script your_notebook.ipynb
```

Copy the useful Python code into `app.py`, replacing Colab-only code such as:

- `from google.colab import files`
- `drive.mount(...)`
- `!pip install ...`
- `display(...)`
- `input(...)`

Use Streamlit widgets instead:

- `st.file_uploader`
- `st.text_input`
- `st.selectbox`
- `st.button`
- `st.dataframe`
- `st.pyplot`

## Hugging Face Model

Model is **not** in `git` (47M). App does `hf_hub_download(repo_id="mayurgp/sports-classifier", filename="sports_classifier.pkl")` at runtime. Verified live: `https://huggingface.co/mayurgp/sports-classifier/resolve/main/sports_classifier.pkl` (302 → CDN).

- Public HF repo: no token needed (current repo is public).
- Private HF repo: set `HF_TOKEN` in Streamlit Cloud → **Settings → Secrets**:
  ```toml
  HF_TOKEN = "hf_..."
  HF_REPO_ID = "mayurgp/sports-classifier"
  HF_FILENAME = "sports_classifier.pkl"
  ```
  Locally create `.streamlit/secrets.toml` (ignored by `.gitignore`).

HF Picklescan shows `Unsafe` for `sports_classifier.pkl` — expected for fastai pickle exports (contains `fastai.learner.Learner` imports). Download only from trusted repo. To remove warning, re-export to `safetensors`/`model.pth` + `vocab.json`.

## Push to GitHub

```bash
git remote add origin git@github.com:pmayur/game-state-vision.git
git push -u origin main
```

## Deploy

Deploy from Streamlit Community Cloud:

- Repository: `pmayur/game-state-vision`
- Branch: `main`
- Main file path: `app.py`
- Python version: `3.11` (see `.python-version`)

Then: `https://share.streamlit.io` → New app → Deploy.
