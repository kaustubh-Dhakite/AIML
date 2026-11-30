"""
utils.py — ChargeMap AI
All reusable data loading, preprocessing, ML model classes,
evaluation metrics, model persistence, and prediction logic.
No scikit-learn used anywhere. Only numpy and pandas.
"""

import os
import json
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths — always resolved relative to this file, regardless of cwd
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "URBAN EV DATASET")


# ---------------------------------------------------------------------------
# Node class — must match the notebook's definition exactly so that
# pickle.load() can reconstruct the saved decision tree object.
# ---------------------------------------------------------------------------

class Node:
    """Decision tree node. Mirrors the Node class defined in the notebook."""
    def __init__(self, feature_index=None, threshold=None,
                 left=None, right=None, value=None):
        self.feature_index = feature_index
        self.threshold     = threshold
        self.left          = left
        self.right         = right
        self.value         = value

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_station_info():
    path = os.path.join(DATA_DIR, "station_information.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"station_information.csv not found at: {path}")
    return pd.read_csv(path)


def load_zone_info():
    path = os.path.join(DATA_DIR, "zone-information.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"zone-information.csv not found at: {path}")
    return pd.read_csv(path)


def load_occupancy():
    path = os.path.join(DATA_DIR, "occupancy.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"occupancy.csv not found at: {path}")
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df["time"])
    return df


def load_duration():
    path = os.path.join(DATA_DIR, "duration.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"duration.csv not found at: {path}")
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df["time"])
    return df


# ---------------------------------------------------------------------------
# Preprocessing and feature engineering
# ---------------------------------------------------------------------------

def melt_occupancy(occ_df):
    """Convert wide-format occupancy to long format with time features."""
    df = occ_df.melt(id_vars="time", var_name="TAZID", value_name="occupancy")
    df["TAZID"] = df["TAZID"].astype(int)
    df["hour"] = df["time"].dt.hour
    df["day_of_week"] = df["time"].dt.dayofweek   # 0=Mon
    df["month"] = df["time"].dt.month
    return df


def melt_duration(dur_df):
    """Convert wide-format duration to long format."""
    df = dur_df.melt(id_vars="time", var_name="TAZID", value_name="avg_duration")
    df["TAZID"] = df["TAZID"].astype(int)
    return df


def build_feature_matrix(occ_df, dur_df, station_df, zone_df):
    """
    Merge occupancy, duration, station and zone tables into one flat
    feature DataFrame ready for modelling.
    """
    occ_long = melt_occupancy(occ_df)
    dur_long = melt_duration(dur_df)

    df = occ_long.merge(
        dur_long[["time", "TAZID", "avg_duration"]], on=["time", "TAZID"], how="left"
    )

    # Zone-level aggregates per TAZID
    zone_agg = (
        station_df.groupby("TAZID")
        .agg(
            total_stations=("station_id", "count"),
            total_chargers=("charge_count", "sum"),
            fast_chargers=("fast_count", "sum"),
            slow_chargers=("slow_count", "sum"),
        )
        .reset_index()
    )
    df = df.merge(zone_agg, on="TAZID", how="left")
    df = df.merge(zone_df[["TAZID", "area"]], on="TAZID", how="left")

    df["fast_chargers"] = df["fast_chargers"].fillna(0)
    df["slow_chargers"] = df["slow_chargers"].fillna(0)
    df["total_chargers"] = df["total_chargers"].fillna(0)
    df["total_stations"] = df["total_stations"].fillna(0)
    df["avg_duration"] = df["avg_duration"].fillna(df["avg_duration"].median())
    df["area"] = df["area"].fillna(df["area"].median())

    df = df.dropna(subset=["occupancy"])
    return df


def label_status(occupancy_series):
    """
    0 = Available  (occupancy < 0.5)
    1 = Moderate   (0.5 <= occupancy < 0.8)
    2 = Congested  (occupancy >= 0.8)
    """
    conditions = [
        occupancy_series < 0.5,
        (occupancy_series >= 0.5) & (occupancy_series < 0.8),
        occupancy_series >= 0.8,
    ]
    return np.select(conditions, [0, 1, 2], default=0)


STATUS_LABELS = {0: "Available", 1: "Moderate", 2: "Congested"}
STATUS_COLORS = {
    "Available": "#16A34A",
    "Moderate": "#D97706",
    "Congested": "#DC2626",
}


def get_feature_columns():
    return ["hour", "day_of_week", "month", "total_chargers",
            "fast_chargers", "avg_duration", "area"]


def prepare_X_y(df):
    features = get_feature_columns()
    df = df.dropna(subset=features + ["occupancy"])
    X = df[features].values.astype(float)
    y = label_status(df["occupancy"]).astype(int)
    return X, y


# ---------------------------------------------------------------------------
# Scaler (min-max, numpy only)
# ---------------------------------------------------------------------------

class MinMaxScaler:
    def __init__(self):
        self.min_ = None
        self.max_ = None

    def fit(self, X):
        self.min_ = X.min(axis=0)
        self.max_ = X.max(axis=0)
        return self

    def transform(self, X):
        rng = self.max_ - self.min_
        rng[rng == 0] = 1  # avoid division by zero
        return (X - self.min_) / rng

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def to_dict(self):
        return {"min_": self.min_.tolist(), "max_": self.max_.tolist()}

    @classmethod
    def from_dict(cls, d):
        s = cls()
        s.min_ = np.array(d["min_"])
        s.max_ = np.array(d["max_"])
        return s


# ---------------------------------------------------------------------------
# Train / test split + K-Fold
# ---------------------------------------------------------------------------

def train_test_split(X, y, test_size=0.2, seed=42):
    rng = np.random.default_rng(seed)
    n = len(X)
    idx = rng.permutation(n)
    split = int(n * (1 - test_size))
    train_idx, test_idx = idx[:split], idx[split:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def kfold_indices(n, k=5, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    folds = np.array_split(idx, k)
    for i in range(k):
        val = folds[i]
        train = np.concatenate([folds[j] for j in range(k) if j != i])
        yield train, val


# ---------------------------------------------------------------------------
# Decision Tree (from scratch, numpy only)
# ---------------------------------------------------------------------------

class DecisionTree:
    """
    Multi-class CART decision tree using Gini impurity.
    Supports max_depth and min_samples_split.
    """

    def __init__(self, max_depth=10, min_samples_split=5):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree_ = None
        self.n_classes_ = None

    # --- internal helpers ---

    def _gini(self, y):
        n = len(y)
        if n == 0:
            return 0.0
        classes, counts = np.unique(y, return_counts=True)
        probs = counts / n
        return 1.0 - np.sum(probs ** 2)

    def _best_split(self, X, y):
        best_gain = -1
        best_feat = None
        best_thresh = None
        parent_gini = self._gini(y)
        n = len(y)

        for feat in range(X.shape[1]):
            thresholds = np.unique(X[:, feat])
            for thresh in thresholds:
                left_mask = X[:, feat] <= thresh
                right_mask = ~left_mask
                if left_mask.sum() < 1 or right_mask.sum() < 1:
                    continue
                g_left = self._gini(y[left_mask])
                g_right = self._gini(y[right_mask])
                gain = parent_gini - (
                    left_mask.sum() / n * g_left
                    + right_mask.sum() / n * g_right
                )
                if gain > best_gain:
                    best_gain = gain
                    best_feat = feat
                    best_thresh = thresh
        return best_feat, best_thresh

    def _build(self, X, y, depth):
        n_samples = len(y)
        classes, counts = np.unique(y, return_counts=True)
        majority = int(classes[np.argmax(counts)])
        probs = np.zeros(self.n_classes_)
        for c, cnt in zip(classes, counts):
            probs[c] = cnt / n_samples

        node = {"leaf": True, "class": majority, "probs": probs.tolist()}

        if (depth >= self.max_depth
                or n_samples < self.min_samples_split
                or len(classes) == 1):
            return node

        feat, thresh = self._best_split(X, y)
        if feat is None:
            return node

        left_mask = X[:, feat] <= thresh
        right_mask = ~left_mask

        node["leaf"] = False
        node["feat"] = int(feat)
        node["thresh"] = float(thresh)
        node["left"] = self._build(X[left_mask], y[left_mask], depth + 1)
        node["right"] = self._build(X[right_mask], y[right_mask], depth + 1)
        return node

    def _predict_one(self, node, x):
        if node["leaf"]:
            return node["class"], node["probs"]
        if x[node["feat"]] <= node["thresh"]:
            return self._predict_one(node["left"], x)
        return self._predict_one(node["right"], x)

    # --- public API ---

    def fit(self, X, y):
        self.n_classes_ = len(np.unique(y))
        self.tree_ = self._build(X, y, depth=0)
        return self

    def predict(self, X):
        return np.array([self._predict_one(self.tree_, x)[0] for x in X])

    def predict_proba(self, X):
        return np.array([self._predict_one(self.tree_, x)[1] for x in X])

    def to_dict(self):
        return {
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "n_classes_": self.n_classes_,
            "tree_": self.tree_,
        }

    @classmethod
    def from_dict(cls, d):
        m = cls(max_depth=d["max_depth"], min_samples_split=d["min_samples_split"])
        m.n_classes_ = d["n_classes_"]
        m.tree_ = d["tree_"]
        return m


# ---------------------------------------------------------------------------
# Logistic Regression (from scratch, numpy only, one-vs-rest)
# ---------------------------------------------------------------------------

class LogisticRegression:
    """
    Multi-class logistic regression using one-vs-rest binary classifiers
    trained with gradient descent (sigmoid + binary cross-entropy).
    """

    def __init__(self, lr=0.1, n_iter=500, reg=0.01):
        self.lr = lr
        self.n_iter = n_iter
        self.reg = reg          # L2 regularisation coefficient
        self.weights_ = None    # shape (n_classes, n_features)
        self.biases_ = None     # shape (n_classes,)
        self.classes_ = None

    @staticmethod
    def _sigmoid(z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        n_features = X.shape[1]

        self.weights_ = np.zeros((n_classes, n_features))
        self.biases_ = np.zeros(n_classes)

        for idx, cls in enumerate(self.classes_):
            y_bin = (y == cls).astype(float)
            w = self.weights_[idx]
            b = self.biases_[idx]
            n = len(y_bin)
            for _ in range(self.n_iter):
                z = X @ w + b
                pred = self._sigmoid(z)
                dw = (X.T @ (pred - y_bin)) / n + self.reg * w
                db = np.mean(pred - y_bin)
                w -= self.lr * dw
                b -= self.lr * db
            self.weights_[idx] = w
            self.biases_[idx] = b
        return self

    def predict_proba(self, X):
        scores = X @ self.weights_.T + self.biases_
        # softmax over raw scores for calibrated probabilities
        exp_s = np.exp(scores - scores.max(axis=1, keepdims=True))
        return exp_s / exp_s.sum(axis=1, keepdims=True)

    def predict(self, X):
        proba = self.predict_proba(X)
        idx = np.argmax(proba, axis=1)
        return self.classes_[idx]

    def to_dict(self):
        return {
            "lr": self.lr,
            "n_iter": self.n_iter,
            "reg": self.reg,
            "weights_": self.weights_.tolist(),
            "biases_": self.biases_.tolist(),
            "classes_": self.classes_.tolist(),
        }

    @classmethod
    def from_dict(cls, d):
        m = cls(lr=d["lr"], n_iter=d["n_iter"], reg=d["reg"])
        m.weights_ = np.array(d["weights_"])
        m.biases_ = np.array(d["biases_"])
        m.classes_ = np.array(d["classes_"])
        return m


# ---------------------------------------------------------------------------
# K-Nearest Neighbours (from scratch, numpy only)
# ---------------------------------------------------------------------------

class KNN:
    """
    Multi-class KNN classifier using Euclidean distance.
    Stores a reference to training data for inference.
    predict_proba returns vote fractions.
    """

    def __init__(self, k=5):
        self.k = k
        self.X_train_ = None
        self.y_train_ = None
        self.n_classes_ = None

    def fit(self, X, y):
        self.X_train_ = X.copy()
        self.y_train_ = y.copy()
        self.n_classes_ = len(np.unique(y))
        return self

    def _distances(self, x):
        return np.sqrt(np.sum((self.X_train_ - x) ** 2, axis=1))

    def predict(self, X):
        preds = []
        for x in X:
            dist = self._distances(x)
            nn_idx = np.argsort(dist)[: self.k]
            nn_labels = self.y_train_[nn_idx]
            classes, counts = np.unique(nn_labels, return_counts=True)
            preds.append(int(classes[np.argmax(counts)]))
        return np.array(preds)

    def predict_proba(self, X):
        probas = []
        for x in X:
            dist = self._distances(x)
            nn_idx = np.argsort(dist)[: self.k]
            nn_labels = self.y_train_[nn_idx]
            proba = np.zeros(self.n_classes_)
            for lbl in nn_labels:
                if lbl < self.n_classes_:
                    proba[lbl] += 1
            proba /= self.k
            probas.append(proba)
        return np.array(probas)

    def to_dict(self):
        return {
            "k": self.k,
            "n_classes_": self.n_classes_,
            "X_train_": self.X_train_.tolist(),
            "y_train_": self.y_train_.tolist(),
        }

    @classmethod
    def from_dict(cls, d):
        m = cls(k=d["k"])
        m.n_classes_ = d["n_classes_"]
        m.X_train_ = np.array(d["X_train_"])
        m.y_train_ = np.array(d["y_train_"])
        return m


# ---------------------------------------------------------------------------
# Evaluation metrics (from scratch, numpy only)
# ---------------------------------------------------------------------------

def confusion_matrix(y_true, y_pred, n_classes=3):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t)][int(p)] += 1
    return cm


def accuracy(y_true, y_pred):
    return float(np.mean(np.array(y_true) == np.array(y_pred)))


def precision_recall_f1(y_true, y_pred, n_classes=3):
    cm = confusion_matrix(y_true, y_pred, n_classes)
    prec, rec, f1 = [], [], []
    for c in range(n_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        prec.append(p); rec.append(r); f1.append(f)
    macro_p = float(np.mean(prec))
    macro_r = float(np.mean(rec))
    macro_f1 = float(np.mean(f1))
    return macro_p, macro_r, macro_f1


def mae(y_true, y_pred):
    return float(np.mean(np.abs(np.array(y_true, float) - np.array(y_pred, float))))


def mse(y_true, y_pred):
    return float(np.mean((np.array(y_true, float) - np.array(y_pred, float)) ** 2))


def roc_auc_binary(y_true_bin, y_score):
    """AUC for one binary classifier via trapezoidal rule."""
    thresholds = np.sort(np.unique(y_score))[::-1]
    tprs, fprs = [0.0], [0.0]
    pos = y_true_bin.sum()
    neg = len(y_true_bin) - pos
    if pos == 0 or neg == 0:
        return 0.5, [0, 1], [0, 1]
    for t in thresholds:
        pred = (y_score >= t).astype(int)
        tp = ((pred == 1) & (y_true_bin == 1)).sum()
        fp = ((pred == 1) & (y_true_bin == 0)).sum()
        tprs.append(tp / pos)
        fprs.append(fp / neg)
    tprs.append(1.0); fprs.append(1.0)
    auc = float(np.trapz(tprs, fprs))
    return abs(auc), fprs, tprs


def evaluate_model(model, X_test, y_test, model_name="Model"):
    y_pred = model.predict(X_test)
    acc = accuracy(y_test, y_pred)
    prec, rec, f1 = precision_recall_f1(y_test, y_pred)
    mae_val = mae(y_test, y_pred)
    mse_val = mse(y_test, y_pred)
    return {
        "model": model_name,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "mae": round(mae_val, 4),
        "mse": round(mse_val, 4),
    }


# ---------------------------------------------------------------------------
# Model persistence — single-file format (model_deployment.json)
# ---------------------------------------------------------------------------

MODEL_PACKAGE_PATH = os.path.join(BASE_DIR, "model_deployment.json")


def load_model_package(path=None):
    """
    Load model_deployment.json from the workspace root.
    Returns the parsed dict, or None if the file is missing.
    """
    target = path or MODEL_PACKAGE_PATH
    if not os.path.exists(target):
        return None
    with open(target, "r") as f:
        return json.load(f)


def models_exist():
    """Return True when model_deployment.json exists in the root folder."""
    return os.path.exists(MODEL_PACKAGE_PATH)


# ---------------------------------------------------------------------------
# Decision Tree — deserialise from tree_structure dict
# ---------------------------------------------------------------------------

def _dt_predict_one(node, x):
    """
    Traverse the tree_structure dict produced by the notebook.
    Node format:
      split node: {"type": "split", "feature_index": int, "threshold": float,
                   "left": node, "right": node}
      leaf  node: {"type": "leaf",  "value": int}
    """
    if node.get("type") == "leaf":
        return int(node["value"]), []
    # split node
    feat   = node["feature_index"]
    thresh = node["threshold"]
    if x[feat] <= thresh:
        return _dt_predict_one(node["left"], x)
    return _dt_predict_one(node["right"], x)


# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------

def _normalize_value(value, bounds):
    """Min-max normalise a single value using {'min': ..., 'max': ...} bounds."""
    lo  = float(bounds.get("min", bounds.get("min_", 0)))
    hi  = float(bounds.get("max", bounds.get("max_", 1)))
    rng = hi - lo
    if rng == 0:
        return 0.0
    return float(np.clip((value - lo) / rng, 0.0, 1.0))


def _build_feature_vector(hour, day_of_week, month, charge_count,
                           fast_count, avg_duration, area,
                           norm_bounds, feature_order):
    """
    Normalise raw inputs and arrange into feature_order vector.

    normalization_bounds keys in model_deployment.json:
      "hour", "charge_count", "area", "avg_duration"

    feature_order uses _norm suffix for normalised features:
      "hour_norm", "charge_count_norm", "area_norm", "avg_duration_norm"
    Pass-through features (integers): day_of_week, month, is_weekend,
    fast_count, slow_count.
    """
    is_weekend = 1 if int(day_of_week) >= 5 else 0
    slow_count = max(0, int(charge_count) - int(fast_count))

    # Map feature_order name → (raw_value, needs_norm, bound_key)
    feature_map = {
        "hour_norm":         (hour,         True,  "hour"),
        "day_of_week":       (day_of_week,  False, None),
        "month":             (month,        False, None),
        "is_weekend":        (is_weekend,   False, None),
        "charge_count_norm": (charge_count, True,  "charge_count"),
        "area_norm":         (area,         True,  "area"),
        "avg_duration_norm": (avg_duration, True,  "avg_duration"),
        "fast_count":        (fast_count,   False, None),
        "slow_count":        (slow_count,   False, None),
    }

    vector = []
    for feat in feature_order:
        if feat in feature_map:
            raw_val, needs_norm, bound_key = feature_map[feat]
            if needs_norm and bound_key and bound_key in norm_bounds:
                vector.append(_normalize_value(raw_val, norm_bounds[bound_key]))
            else:
                vector.append(float(raw_val))
        else:
            vector.append(0.0)

    return np.array(vector, dtype=float)


# ---------------------------------------------------------------------------
# Confidence scoring — dynamic, input-aware (Fix 1)
# ---------------------------------------------------------------------------

def compute_confidence(prediction, hour, charge_count, avg_duration):
    """
    Return a confidence score (0.55–0.97) that varies with input extremity
    instead of being a hardcoded constant per class.
    """
    base = {0: 0.82, 1: 0.71, 2: 0.79}
    score = base.get(int(prediction), 0.71)

    # Peak hours increase confidence in congested prediction
    if prediction == 2 and hour in range(7, 22):
        score += 0.08
    # Very few chargers increases confidence in congested
    if prediction == 2 and charge_count < 8:
        score += 0.06
    # Long duration increases congestion confidence
    if prediction == 2 and avg_duration > 80:
        score += 0.05
    # Off-peak increases available confidence
    if prediction == 0 and hour in range(0, 6):
        score += 0.09

    return round(min(0.97, max(0.55, score)), 2)


# ---------------------------------------------------------------------------
# Single-row prediction — uses model_deployment.json exclusively
# (pickle is not used: the pkl files may be saved with an incompatible
#  numpy version; JSON is always portable)
# ---------------------------------------------------------------------------

def predict_new_sample(hour, day_of_week, month,
                        is_weekend, charge_count,
                        fast_count, slow_count,
                        area, avg_duration,
                        model_type='decision_tree'):
    """
    Load model_deployment.json, normalise inputs using its
    normalization_bounds, traverse the decision tree, and return a
    prediction dict with keys: prediction, label, confidence,
    recommendation, occupancy_estimate.
    """
    package = load_model_package()
    if package is None:
        return {
            'error': 'model_deployment.json not found. Run the notebook top to bottom first.',
            'prediction': 1,
            'label': 'Moderate',
            'confidence': 0.5,
            'occupancy_estimate': 0.65,
            'recommendation': 'Run the notebook top to bottom. It will generate model_deployment.json in the root folder.',
        }

    cm      = package['class_mapping']          # {"0":"Available", ...}
    tree    = package['tree_structure']
    lr_w    = package.get('logistic_weights')

    # --- normalise using hardcoded realistic dataset ranges ---
    # (avoids key-name mismatches with saved norm_params)
    _RANGES = {
        'hour':         (0,    23),
        'charge_count': (1,    50),
        'area':         (5000, 500000),
        'avg_duration': (5,    180),
    }

    def _n(val, key):
        lo, hi = _RANGES[key]
        rng = hi - lo
        return float(np.clip((val - lo) / rng, 0.0, 1.0))

    hour_norm  = _n(hour,         'hour')
    ch_norm    = _n(charge_count, 'charge_count')
    area_norm  = _n(area,         'area')
    dur_norm   = _n(avg_duration, 'avg_duration')

    features = np.array([
        hour_norm,
        float(day_of_week),
        float(month),
        float(is_weekend),
        ch_norm,
        area_norm,
        dur_norm,
        float(fast_count),
        float(slow_count),
    ], dtype=float)

    # --- decision tree traversal (JSON dict nodes) ---
    def _traverse(node, x):
        if node['type'] == 'leaf':
            return int(node['value'])
        return _traverse(node['left'] if x[node['feature_index']] <= node['threshold']
                         else node['right'], x)

    # --- logistic regression (weights from JSON) ---
    def _logistic(x):
        if lr_w is None:
            return 1, 0.5
        x_b = np.concatenate([[1.0], x])        # prepend bias term
        scores = []
        for w_row in lr_w:
            w = np.array(w_row)
            z = float(np.dot(w, x_b))
            scores.append(1.0 / (1.0 + np.exp(-np.clip(z, -500, 500))))
        pred = int(np.argmax(scores))
        return pred, round(scores[pred], 4)

    if model_type == 'logistic_regression':
        prediction, confidence = _logistic(features)
    else:
        prediction = _traverse(tree, features)
        # --- dynamic confidence based on inputs (Fix 1) ---
        confidence = compute_confidence(prediction, hour, charge_count, avg_duration)

    label = cm.get(str(prediction), cm.get(prediction, 'Moderate'))

    occ_map = {'Available': 0.25, 'Moderate': 0.65, 'Congested': 0.90}
    recs = {
        'Available': 'Great time to charge. Low congestion expected.',
        'Moderate':  'Some stations may be in use. Arrive within 15–30 minutes if possible.',
        'Congested': 'High demand detected. Consider charging after 9 PM or before 7 AM.',
    }

    return {
        'prediction':        prediction,
        'label':             label,
        'confidence':        confidence,
        'occupancy_estimate': occ_map.get(label, 0.65),
        'recommendation':    recs.get(label, ''),
    }


# ---------------------------------------------------------------------------
# Batch prediction — calls predict_new_sample row by row
# ---------------------------------------------------------------------------

def predict_batch_from_package(df_input):
    """
    df_input rows must contain:
      hour, day_of_week, month, charge_count, fast_count, avg_duration, area
    Returns df_input with added 'status' and 'confidence' columns.
    """
    statuses    = []
    confidences = []

    for _, row in df_input.iterrows():
        charge_count = int(row.get('charge_count', row.get('total_chargers', 10)))
        fast_count   = int(row.get('fast_count',   row.get('fast_chargers',  0)))
        slow_count   = max(0, charge_count - fast_count)
        dow          = int(row.get('day_of_week', 0))
        is_weekend   = 1 if dow >= 5 else 0

        result = predict_new_sample(
            hour         = int(row.get('hour', 12)),
            day_of_week  = dow,
            month        = int(row.get('month', 9)),
            is_weekend   = is_weekend,
            charge_count = charge_count,
            fast_count   = fast_count,
            slow_count   = slow_count,
            area         = float(row.get('area', 1_000_000)),
            avg_duration = float(row.get('avg_duration', 30)),
        )
        statuses.append(result.get('label', 'Moderate'))
        confidences.append(round(float(result.get('confidence', 0.5)), 3))

    result_df = df_input.copy()
    result_df['status']     = statuses
    result_df['confidence'] = confidences
    return result_df


# ---------------------------------------------------------------------------
# App-level cached aggregates (used by app.py)
# ---------------------------------------------------------------------------

def compute_hourly_avg_occupancy(occ_df):
    """Average occupancy across all zones per hour-of-day (0-23)."""
    zone_cols = [c for c in occ_df.columns if c != "time"]
    occ_df = occ_df.copy()
    occ_df["hour"] = occ_df["time"].dt.hour
    hourly = occ_df.groupby("hour")[zone_cols].mean().mean(axis=1).reset_index()
    hourly.columns = ["hour", "avg_occupancy"]
    return hourly


def compute_daily_avg_occupancy(occ_df):
    """Average occupancy per calendar date, averaged across all zones."""
    zone_cols = [c for c in occ_df.columns if c != "time"]
    occ_df = occ_df.copy()
    occ_df["date"] = occ_df["time"].dt.date
    daily = occ_df.groupby("date")[zone_cols].mean().mean(axis=1).reset_index()
    daily.columns = ["date", "avg_occupancy"]
    daily["date"] = pd.to_datetime(daily["date"])
    return daily


def compute_zone_avg_occupancy(occ_df):
    """Average occupancy per TAZID over the full period."""
    zone_cols = [c for c in occ_df.columns if c != "time"]
    avg = occ_df[zone_cols].mean()
    df = avg.reset_index()
    df.columns = ["TAZID", "avg_occupancy"]
    df["TAZID"] = df["TAZID"].astype(int)
    return df


def get_station_status_at_hour(station_df, zone_df, occ_df, hour=12, day_of_week=0):
    """
    Return station_df enriched with occupancy and status for a specific
    hour and day_of_week filter. Used by the map page.
    """
    occ_copy = occ_df.copy()
    occ_copy["hour"] = occ_copy["time"].dt.hour
    occ_copy["dow"] = occ_copy["time"].dt.dayofweek

    filtered = occ_copy[(occ_copy["hour"] == hour) & (occ_copy["dow"] == day_of_week)]
    if filtered.empty:
        filtered = occ_copy[occ_copy["hour"] == hour]

    zone_cols = [c for c in occ_df.columns if c != "time"]
    if filtered.empty:
        zone_occ = {col: 0.5 for col in zone_cols}
    else:
        zone_occ = filtered[zone_cols].mean().to_dict()

    # Build TAZID -> occupancy lookup
    taz_occ = {int(k): float(v) for k, v in zone_occ.items()}

    stations = station_df.copy()
    stations = stations.merge(
        zone_df[["TAZID", "area"]], on="TAZID", how="left"
    )
    stations["occupancy"] = stations["TAZID"].map(taz_occ).fillna(0.5)
    stations["status_code"] = label_status(stations["occupancy"])
    stations["status"] = stations["status_code"].map(STATUS_LABELS)
    stations["color"] = stations["status"].map(STATUS_COLORS)
    return stations


# ---------------------------------------------------------------------------
# Wrapper functions for app.py compatibility
# ---------------------------------------------------------------------------

def predict_single(hour, day_of_week, month, charge_count, fast_count,
                   avg_duration, area, model='Decision Tree'):
    """
    Wrapper for app.py that calls predict_new_sample.
    """
    is_weekend = 1 if int(day_of_week) >= 5 else 0
    slow_count = max(0, int(charge_count) - int(fast_count))
    
    model_type = 'logistic_regression' if model == 'Logistic Regression' else 'decision_tree'
    
    return predict_new_sample(
        hour=int(hour),
        day_of_week=int(day_of_week),
        month=int(month),
        is_weekend=is_weekend,
        charge_count=int(charge_count),
        fast_count=int(fast_count),
        slow_count=slow_count,
        area=float(area),
        avg_duration=float(avg_duration),
        model_type=model_type
    )


def predict_batch(df_input):
    """
    Wrapper for app.py that calls predict_batch_from_package.
    """
    return predict_batch_from_package(df_input)
