import streamlit as st
from PIL import Image
from pathlib import Path

# Fix for fastai/plum Resolver pickle issue when loading model exported on Python 3.12
# Model was exported with plum-dispatch where Resolver had __dict__, newer plum uses __slots__
try:
    import plum._resolver as _plum_resolver
    if hasattr(_plum_resolver.Resolver, "__slots__"):
        def _resolver_getstate(self):
            return {slot: getattr(self, slot) for slot in _plum_resolver.Resolver.__slots__ if hasattr(self, slot)}
        def _resolver_setstate(self, state):
            for k, v in state.items():
                object.__setattr__(self, k, v)
        if not hasattr(_plum_resolver.Resolver, "_patched_for_fastai"):
            _plum_resolver.Resolver.__getstate__ = _resolver_getstate
            _plum_resolver.Resolver.__setstate__ = _resolver_setstate
            _plum_resolver.Resolver._patched_for_fastai = True
except Exception:
    pass

st.set_page_config(page_title="Game State Vision", layout="centered")

st.title("Game State Vision")
st.caption("Upload a sports image — model will predict the sport.")

# HF repo can be overridden via Streamlit secrets or env
# For private HF repos, set HF_TOKEN in Streamlit Cloud → Settings → Secrets
HF_REPO_ID = st.secrets.get("HF_REPO_ID", "mayurgp/sports-classifier") if hasattr(st, "secrets") else "mayurgp/sports-classifier"
HF_FILENAME = st.secrets.get("HF_FILENAME", "sports_classifier.pkl") if hasattr(st, "secrets") else "sports_classifier.pkl"

# fallback to env var if secrets not set
import os
HF_REPO_ID = os.getenv("HF_REPO_ID", HF_REPO_ID) or "mayurgp/sports-classifier"
HF_FILENAME = os.getenv("HF_FILENAME", HF_FILENAME) or "sports_classifier.pkl"
# ensure fallback if secrets returns None
if not HF_REPO_ID or HF_REPO_ID == "pmayur/game-state-vision":
    HF_REPO_ID = "mayurgp/sports-classifier"

@st.cache_resource(show_spinner="Downloading model from Hugging Face...")
def get_model():
    try:
        from huggingface_hub import hf_hub_download
        from fastai.vision.all import load_learner
    except ImportError as e:
        st.error(f"Missing dependency: {e}. Check requirements.txt")
        st.stop()

    # token for private repos: set HF_TOKEN in Streamlit secrets
    token = None
    try:
        token = st.secrets.get("HF_TOKEN")
    except Exception:
        token = None
    token = token or os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")

    # try HF download
    try:
        model_path = hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=HF_FILENAME,
            token=token,
        )
        learner = load_learner(model_path)
        return learner
    except Exception as e:
        # fallback: local file (for dev without HF access)
        local_path = Path("models/sports_classifier.pkl")
        if local_path.exists():
            st.warning(f"HF download failed ({e}), falling back to local {local_path}")
            from fastai.vision.all import load_learner
            return load_learner(local_path)
        st.error(f"Failed to load model from HF ({HF_REPO_ID}/{HF_FILENAME}): {e}")
        st.info("For private repos, add HF_TOKEN to Streamlit Secrets. Check repo_id/filename.")
        st.stop()

learn = get_model()
vocab = list(learn.dls.vocab) if hasattr(learn.dls, "vocab") else []

with st.expander("Model info"):
    st.write(f"**HF repo:** `{HF_REPO_ID}` | **file:** `{HF_FILENAME}`")
    st.write(f"**Classes:** {len(vocab)}")
    if vocab:
        st.caption(", ".join(vocab[:20]) + (" ..." if len(vocab) > 20 else ""))

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])

if uploaded is None:
    st.info("Upload a JPG/PNG to get a prediction.")
else:
    try:
        img = Image.open(uploaded).convert("RGB")
    except Exception as e:
        st.error(f"Could not open image: {e}")
        st.stop()

    st.image(img, caption="Input image", use_container_width=True)

    with st.spinner("Predicting..."):
        try:
            from fastai.vision.all import PILImage
            # fastai expects a PILImage; create from uploaded bytes
            # Reset file pointer for PILImage.create
            uploaded.seek(0)
            fastai_img = PILImage.create(uploaded)
            pred, pred_idx, probs = learn.predict(fastai_img)
            confidence = float(probs[pred_idx]) if hasattr(probs, "__getitem__") else 0.0
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.stop()

    st.success(f"**Prediction: {pred}**")
    st.metric("Confidence", f"{confidence:.2%}")

    # show top 3
    try:
        import pandas as pd
        top_k = 5
        probs_list = [float(p) for p in probs]
        # get top indices
        sorted_idx = sorted(range(len(probs_list)), key=lambda i: probs_list[i], reverse=True)[:top_k]
        top_data = [{"sport": vocab[i], "prob": probs_list[i]} for i in sorted_idx]
        df = pd.DataFrame(top_data)
        st.bar_chart(df.set_index("sport"))
        st.dataframe(df, use_container_width=True, hide_index=True)
    except Exception:
        pass
