"""Run inference with the sports-classifier model.

Usage:
    python infer.py /path/to/image.png

Downloads sports_classifier.pkl from the Hub (cached locally) and prints
the top-5 predictions.
"""
from __future__ import annotations

import sys

from huggingface_hub import hf_hub_download
from fastai.vision.all import load_learner, PILImage

REPO_ID = "mayurgp/sports-classifier"
FILENAME = "sports_classifier.pkl"


def _patch_plum_resolver() -> None:
    """Fix fastai/plum pickling when the model was exported on a different Python.

    The Resolver gained __slots__ in newer plum versions; without __getstate__/
    __setstate__ shims, load_learner can fail with 'Resolver object has no attribute
    __dict__'. Apply this before loading if you hit that error.
    """
    try:
        import plum._resolver as _resolver
        if not hasattr(_resolver.Resolver, "__slots__"):
            return
        def _getstate(self):
            return {s: getattr(self, s) for s in _resolver.Resolver.__slots__ if hasattr(self, s)}
        def _setstate(self, state):
            for k, v in state.items():
                object.__setattr__(self, k, v)
        _resolver.Resolver.__getstate__ = _getstate
        _resolver.Resolver.__setstate__ = _setstate
        _resolver.Resolver._patched_for_fastai = True
    except Exception:
        pass


def main() -> None:
    image_path = sys.argv[1] if len(sys.argv) > 1 else "test.jpg"

    print("Downloading model from Hub (cached)...")
    model_path = hf_hub_download(repo_id=REPO_ID, filename=FILENAME)

    _patch_plum_resolver()
    learner = load_learner(model_path)

    print(f"Image: {image_path}")
    img = PILImage.create(image_path)
    pred, pred_idx, probs = learner.predict(img)

    print(f"\nPrediction: {pred}")

    print("\nTop 5:")
    import pandas as pd
    top = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)[:5]
    for i in top:
        print(f"  {learner.dls.vocab[i]:20s} {probs[i]:.2%}")


if __name__ == "__main__":
    import sys
    main()