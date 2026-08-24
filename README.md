# Streamlit Colab App

Starter project for converting a Google Colab notebook into a Streamlit app.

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

## Push to GitHub

```bash
git init
git add .
git commit -m "Initial Streamlit app"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```

## Deploy

Deploy from Streamlit Community Cloud:

- Repository: `YOUR_USERNAME/YOUR_REPO`
- Branch: `main`
- Main file path: `app.py`
