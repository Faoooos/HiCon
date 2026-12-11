
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score

RARE_THRESHOLD = 5


def load_tabular(path, label_col, cat_cols=None, header=0):
    """Load a CSV into (X, y, num_cols, cat_cols, num_classes).

    label_col: column name of the label (or None for the last column).
    cat_cols  : list of categorical column names, or "all" for all features.
    """
    df = pd.read_csv(path, header=header)
    if label_col is None:
        y_raw = df.iloc[:, -1].copy()
        X_raw = df.iloc[:, :-1].copy()
        feature_cols = list(X_raw.columns)
    else:
        y_raw = df[label_col].copy()
        X_raw = df.drop(columns=[label_col]).copy()
        feature_cols = list(X_raw.columns)

    cat_cols = feature_cols if cat_cols == "all" else (cat_cols or [])
    cat_set = set(cat_cols)
    num_cols = [c for c in feature_cols if c not in cat_set]

    for c in num_cols:
        X_raw[c] = pd.to_numeric(X_raw[c], errors="coerce")
    for c in cat_cols:
        X_raw[c] = X_raw[c].astype(str)

    y = pd.Categorical(y_raw.astype(str)).codes.astype(np.int64)
    return X_raw, y, num_cols, cat_cols, int(y.max()) + 1


def preprocess(X_raw, y, num_cols, cat_cols, seed, val_frac=0.15, test_frac=0.15):
    """Leakage-free stratified 70/15/15 split + fit-on-train preprocessing."""
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X_raw, y, test_size=(val_frac + test_frac), random_state=seed, stratify=y)
    rel_test = test_frac / (val_frac + test_frac)
    X_va, X_te, y_va, y_te = train_test_split(
        X_tmp, y_tmp, test_size=rel_test, random_state=seed, stratify=y_tmp)

    if num_cols:
        imp = SimpleImputer(strategy="median")
        sc = StandardScaler().fit(imp.fit_transform(X_tr[num_cols]))
        Xtr_num = sc.transform(imp.transform(X_tr[num_cols])).astype(np.float32)
        Xva_num = sc.transform(imp.transform(X_va[num_cols])).astype(np.float32)
        Xte_num = sc.transform(imp.transform(X_te[num_cols])).astype(np.float32)
    else:
        Xtr_num = np.zeros((len(X_tr), 0), np.float32)
        Xva_num = np.zeros((len(X_va), 0), np.float32)
        Xte_num = np.zeros((len(X_te), 0), np.float32)

    if cat_cols:
        imp = SimpleImputer(strategy="most_frequent")
        Xtr_cat = imp.fit_transform(X_tr[cat_cols]).astype(str)
        Xva_cat = imp.transform(X_va[cat_cols]).astype(str)
        Xte_cat = imp.transform(X_te[cat_cols]).astype(str)
        for j, c in enumerate(cat_cols):
            vals, counts = np.unique(Xtr_cat[:, j], return_counts=True)
            rare = set(vals[counts < RARE_THRESHOLD])
            rare_label = f"RARE_{c}"
            Xtr_cat[:, j] = np.where(np.isin(Xtr_cat[:, j], list(rare)), rare_label, Xtr_cat[:, j])
            seen = set(np.unique(Xtr_cat[:, j]))
            Xva_cat[:, j] = np.where(np.isin(Xva_cat[:, j], list(seen)), Xva_cat[:, j], rare_label)
            Xte_cat[:, j] = np.where(np.isin(Xte_cat[:, j], list(seen)), Xte_cat[:, j], rare_label)
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        Xtr_cat = enc.fit_transform(Xtr_cat).astype(np.float32)
        Xva_cat = enc.transform(Xva_cat).astype(np.float32)
        Xte_cat = enc.transform(Xte_cat).astype(np.float32)
    else:
        Xtr_cat = np.zeros((len(X_tr), 0), np.float32)
        Xva_cat = np.zeros((len(X_va), 0), np.float32)
        Xte_cat = np.zeros((len(X_te), 0), np.float32)

    X_train = np.hstack([Xtr_num, Xtr_cat]).astype(np.float32)
    X_val = np.hstack([Xva_num, Xva_cat]).astype(np.float32)
    X_test = np.hstack([Xte_num, Xte_cat]).astype(np.float32)
    meta = {"num_features": X_train.shape[1], "num_classes": int(y.max()) + 1}
    return X_train, X_val, X_test, y_tr, y_va, y_te, meta


def compute_metrics(y_true, logits):
    """Top-1 / Top-3 accuracy, Macro-F1, and MRR from logits (N, C)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(logits, dtype=np.float64)
    n, C = scores.shape
    preds = scores.argmax(axis=1)
    top1 = accuracy_score(y_true, preds)
    macro_f1 = f1_score(y_true, preds, average="macro")
    topk = np.argsort(-scores, axis=1)[:, :min(3, C)]
    top3 = np.mean([y_true[i] in topk[i] for i in range(n)])
    order = np.argsort(-scores, axis=1)
    ranks = np.array([1.0 / (np.where(order[i] == y_true[i])[0][0] + 1) for i in range(n)])
    return {"top1": float(top1), "top3": float(top3), "f1": float(macro_f1), "mrr": float(ranks.mean())}
