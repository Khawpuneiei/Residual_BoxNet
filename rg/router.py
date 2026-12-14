"""Learn on pool prompts only. Test outcomes are available only to the oracle."""
from collections import Counter, defaultdict

import numpy as np

from .io import key

ARMS = ("base", "A", "B")
CLASSES = dict(zip(("solved", "nearly", "sometimes"), ARMS))


def features(base, prompts):
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModel.from_pretrained(
        base, torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32
    ).to(device).eval()
    vectors = {}
    with torch.inference_mode():
        for pid, text in prompts.items():
            ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
            h = model(input_ids=ids, use_cache=False).last_hidden_state
            vectors[pid] = h[0].float().mean(dim=0).cpu().numpy()
    return vectors


def fit_predict(pool_groups, vectors, test_ids):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    ids = sorted(i for i, g in pool_groups.items() if g in CLASSES)
    if set(test_ids).intersection(pool_groups):
        raise ValueError("router training and evaluation overlap")
    X = np.stack([vectors[i] for i in ids])
    y = [CLASSES[pool_groups[i]] for i in ids]
    model = make_pipeline(StandardScaler(), LogisticRegression(
        C=0.1, max_iter=2000, class_weight="balanced"))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    accuracy = cross_val_score(model, X, y, cv=cv, error_score="raise")
    model.fit(X, y)
    predictions = model.predict(np.stack([vectors[i] for i in test_ids]))
    return dict(zip(test_ids, predictions.tolist())), {
        "folds": accuracy.tolist(), "cv_accuracy": float(accuracy.mean()),
        "majority_rate": max(Counter(y).values()) / len(y), "counts": dict(Counter(y)),
    }


def oracle(arms):
    wins = defaultdict(Counter)
    for arm in ARMS:
        for r in arms[arm]:
            wins[r["id"]][arm] += int(r["label"] == "solved")
    return {pid: max(ARMS, key=lambda arm: counts[arm]) for pid, counts in wins.items()}


def reuse(arms, choices):
    rows = {arm: {key(r): r for r in arms[arm]} for arm in ARMS}
    ref = rows["base"].keys()
    if any(a.keys() != ref for a in rows.values()):
        raise ValueError("arms must have identical sample keys")
    return [rows[choices[k[0]]][k] for k in sorted(ref)]
