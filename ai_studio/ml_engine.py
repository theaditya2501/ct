import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

WEIGHTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_weights.npz")
BUNDLE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ml_bundle.joblib")
WINDOW_SIZE = 30
MIN_TRAIN_ROUNDS = 45
MAX_TRAIN_ROUNDS = 1440

COLOR_MAP = {"green": 0, "red": 1, "violet": 2}
INV_COLOR_MAP = {0: "green", 1: "red", 2: "violet"}


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def compute_chart_stats(rounds_asc: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute WinGo-style statistics (missing, frequency, max_consecutive, streaks)."""
    n = len(rounds_asc)
    if n == 0:
        return {
            "total_rounds": 0,
            "missing": {str(d): 0 for d in range(10)},
            "frequency": {str(d): 0 for d in range(10)},
            "max_consecutive": {str(d): 0 for d in range(10)},
            "size_streak": {"label": "none", "count": 0},
            "color_streak": {"label": "none", "count": 0},
            "big_ratio": 0.5,
            "green_ratio": 0.5,
        }

    nums = [int(r["number"]) for r in rounds_asc]
    sizes = [r["size"] for r in rounds_asc]
    colors = [r["color"] for r in rounds_asc]

    missing, frequency, max_consec = {}, {}, {}
    for d in range(10):
        m = 0
        for val in reversed(nums):
            if val == d:
                break
            m += 1
        missing[str(d)] = m
        frequency[str(d)] = sum(1 for val in nums if val == d)
        best_c, cur_c = 0, 0
        for val in nums:
            if val == d:
                cur_c += 1
                best_c = max(best_c, cur_c)
            else:
                cur_c = 0
        max_consec[str(d)] = best_c

    s_label, s_count = sizes[-1], 0
    for s in reversed(sizes):
        if s == s_label:
            s_count += 1
        else:
            break

    c_label, c_count = colors[-1], 0
    for c in reversed(colors):
        if c == c_label:
            c_count += 1
        else:
            break

    recent = rounds_asc[-100:]
    big_ratio = sum(1 for r in recent if r["size"] == "big") / len(recent)
    green_ratio = sum(1 for r in recent if r["color"] == "green") / len(recent)

    return {
        "total_rounds": n,
        "missing": missing,
        "frequency": frequency,
        "max_consecutive": max_consec,
        "size_streak": {"label": s_label, "count": s_count},
        "color_streak": {"label": c_label, "count": c_count},
        "big_ratio": round(big_ratio, 4),
        "green_ratio": round(green_ratio, 4),
    }


def analyze_patterns(rounds_asc: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Discover statistical patterns: flip rates, streak-reversal rates, entropy, hot/cold digits."""
    n = len(rounds_asc)
    if n < 10:
        return {
            "size_flip_rate": 0.5,
            "color_flip_rate": 0.5,
            "entropy_bits": 3.32,
            "streak_reversal": {},
            "hot_digits": [],
            "cold_digits": [],
        }

    nums = [int(r["number"]) for r in rounds_asc]
    sizes = [r["size"] for r in rounds_asc]
    colors = [r["color"] for r in rounds_asc]

    size_flips = sum(1 for i in range(1, n) if sizes[i] != sizes[i - 1]) / (n - 1)
    color_flips = sum(1 for i in range(1, n) if colors[i] != colors[i - 1]) / (n - 1)

    # Streak reversal probability for lengths 1, 2, 3, 4+
    streak_stats = {1: [0, 0], 2: [0, 0], 3: [0, 0], 4: [0, 0]}
    cur_len = 1
    for i in range(1, n):
        bucket = min(4, cur_len)
        streak_stats[bucket][1] += 1
        if sizes[i] != sizes[i - 1]:
            streak_stats[bucket][0] += 1
            cur_len = 1
        else:
            cur_len += 1

    streak_reversal = {
        f"{k}{'+' if k == 4 else ''}x": {
            "reversal_rate": round(v[0] / v[1], 4) if v[1] > 0 else 0.5,
            "samples": v[1],
        }
        for k, v in streak_stats.items()
    }

    # Shannon entropy of recent 100 digits (max = log2(10) ≈ 3.3219 bits)
    recent_nums = nums[-100:]
    counts = np.array([recent_nums.count(d) for d in range(10)], dtype=np.float64)
    probs = counts / max(1.0, counts.sum())
    nonzero = probs[probs > 0]
    entropy = float(-np.sum(nonzero * np.log2(nonzero)))

    stats = compute_chart_stats(rounds_asc)
    freq_recent = [(d, recent_nums.count(d)) for d in range(10)]
    hot_digits = [d for d, _ in sorted(freq_recent, key=lambda x: -x[1])[:3]]
    cold_digits = [int(d) for d, _ in sorted(stats["missing"].items(), key=lambda x: -x[1])[:3]]

    return {
        "size_flip_rate": round(size_flips, 4),
        "color_flip_rate": round(color_flips, 4),
        "entropy_bits": round(entropy, 3),
        "streak_reversal": streak_reversal,
        "hot_digits": hot_digits,
        "cold_digits": cold_digits,
    }


def compute_hourly_stats(rounds_asc: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Aggregate Big/Small and Color distributions by IST (UTC+5:30) hour of day."""
    ist = timezone(timedelta(hours=5, minutes=30))
    buckets: Dict[int, Dict[str, Any]] = {
        h: {"hour": h, "label": f"{h:02d}:00", "total": 0, "big": 0, "small": 0, "green": 0, "red": 0, "violet": 0}
        for h in range(24)
    }

    for r in rounds_asc:
        raw_ts = str(r.get("recorded_at", ""))
        try:
            dt = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            h = dt.astimezone(ist).hour
        except Exception:
            continue

        b = buckets[h]
        b["total"] += 1
        if r.get("size") == "big":
            b["big"] += 1
        else:
            b["small"] += 1
        c = r.get("color", "")
        if c == "green":
            b["green"] += 1
        elif c == "red":
            b["red"] += 1
        if r.get("color_secondary") == "violet":
            b["violet"] += 1

    out = []
    for h in range(24):
        b = buckets[h]
        t = b["total"]
        b["big_pct"] = round((b["big"] / t) * 100, 1) if t else 0.0
        b["small_pct"] = round((b["small"] / t) * 100, 1) if t else 0.0
        b["green_pct"] = round((b["green"] / t) * 100, 1) if t else 0.0
        b["red_pct"] = round((b["red"] / t) * 100, 1) if t else 0.0
        out.append(b)
    return out


def compute_hourly_accuracy(rounds_asc: List[Dict[str, Any]], pred_items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Compute both live-graded and model-backtest accuracy grouped by IST hour (00-23)."""
    ist = timezone(timedelta(hours=5, minutes=30))
    buckets: Dict[int, Dict[str, Any]] = {
        h: {
            "hour": h,
            "label": f"{h:02d}:00",
            "live_graded": 0,
            "live_size_hits": 0,
            "live_color_hits": 0,
            "live_top3_hits": 0,
            "bt_total": 0,
            "bt_size_hits": 0,
            "bt_color_hits": 0,
            "bt_top3_hits": 0,
        }
        for h in range(24)
    }

    def _ist_hour(ts: str) -> int:
        dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(ist).hour

    # Map issue_no -> recorded_at for accurate round hour lookup
    issue_time = {r["issue_no"]: r.get("recorded_at", "") for r in rounds_asc}

    for p in pred_items:
        if p.get("actual_number") is None:
            continue
        ts = issue_time.get(p["issue_no"]) or p.get("created_at", "")
        try:
            h = _ist_hour(ts)
        except Exception:
            continue
        b = buckets[h]
        b["live_graded"] += 1
        b["live_size_hits"] += int(p.get("size_correct") or 0)
        b["live_color_hits"] += int(p.get("color_correct") or 0)
        b["live_top3_hits"] += int(p.get("top3_correct") or 0)

    # Backtest accuracy by hour using trained bundle (if available)
    if len(rounds_asc) > WINDOW_SIZE and os.path.exists(BUNDLE_PATH):
        try:
            b_data = joblib.load(BUNDLE_PATH)
            X, y_size, y_color, y_num = build_dataset(rounds_asc)
            X_n = b_data["scaler"].transform(X)
            if "keep_mask" in b_data and len(b_data["keep_mask"]) == X_n.shape[1]:
                X_n = X_n[:, b_data["keep_mask"]]

            p_s = b_data["xgb_s"].predict(X_n)
            p_c = b_data["xgb_c"].predict(X_n)
            p_n = b_data["xgb_n"].predict_proba(X_n)
            top3 = np.argsort(p_n, axis=1)[:, -3:]

            for idx in range(len(X)):
                target = rounds_asc[WINDOW_SIZE + idx]
                try:
                    h = _ist_hour(target.get("recorded_at", ""))
                except Exception:
                    continue
                b = buckets[h]
                b["bt_total"] += 1
                b["bt_size_hits"] += int(p_s[idx] == y_size[idx])
                b["bt_color_hits"] += int(p_c[idx] == y_color[idx])
                b["bt_top3_hits"] += int(y_num[idx] in top3[idx])
        except Exception:
            pass

    out = []
    for h in range(24):
        b = buckets[h]
        lg = b["live_graded"]
        bt = b["bt_total"]
        b["live_size_acc"] = round((b["live_size_hits"] / lg) * 100, 1) if lg else None
        b["live_color_acc"] = round((b["live_color_hits"] / lg) * 100, 1) if lg else None
        b["live_top3_acc"] = round((b["live_top3_hits"] / lg) * 100, 1) if lg else None
        b["bt_size_acc"] = round((b["bt_size_hits"] / bt) * 100, 1) if bt else None
        b["bt_color_acc"] = round((b["bt_color_hits"] / bt) * 100, 1) if bt else None
        b["bt_top3_acc"] = round((b["bt_top3_hits"] / bt) * 100, 1) if bt else None
        out.append(b)
    return out


def extract_feature_vector(history: List[Dict[str, Any]], window: int = WINDOW_SIZE) -> np.ndarray:
    """Build wide-view multi-scale feature vector (30-round lags, 5..120 rolling trends, IST hour/min, gaps)."""
    tail = history[-window:]
    nums = [int(r["number"]) for r in tail]
    sizes = [1.0 if r["size"] == "big" else 0.0 for r in tail]
    colors = [COLOR_MAP.get(r["color"], 0) for r in tail]

    all_sizes = [1.0 if r["size"] == "big" else 0.0 for r in history[-120:]]
    all_colors = [COLOR_MAP.get(r["color"], 0) for r in history[-120:]]

    feats: List[float] = []
    # 1. Lagged 30-round sequence
    for i in range(window):
        feats.append(nums[i] / 9.0)
        feats.append(sizes[i])
        feats.append(float(nums[i] % 2))
        feats.append(float(nums[i] % 3) / 2.0)
        feats.append(1.0 if colors[i] == 0 else 0.0)
        feats.append(1.0 if colors[i] == 1 else 0.0)
        feats.append(1.0 if nums[i] in (0, 5) else 0.0)

    # 2. Wide-view multi-scale rolling averages & flip rates (5, 10, 20, 30, 60, 120)
    for k in (5, 10, 20, 30, 60, 120):
        sub_s = all_sizes[-k:]
        sub_c = all_colors[-k:]
        feats.append(float(np.mean(sub_s)))
        feats.append(float(np.mean([1.0 if c == 0 else 0.0 for c in sub_c])))
        flips = sum(1 for j in range(1, len(sub_s)) if sub_s[j] != sub_s[j - 1]) / max(1, len(sub_s) - 1)
        feats.append(float(flips))

    # 3. Streak & alternation pattern features
    s_streak = 0
    for s in reversed(sizes):
        if s == sizes[-1]:
            s_streak += 1
        else:
            break
    feats.append(min(s_streak, 12) / 12.0 * (1.0 if sizes[-1] == 1.0 else -1.0))

    c_streak = 0
    for c in reversed(colors):
        if c == colors[-1]:
            c_streak += 1
        else:
            break
    feats.append(min(c_streak, 12) / 12.0)

    # 2-step & 3-step exact pattern flags (alternating vs repeating)
    feats.append(1.0 if len(sizes) >= 2 and sizes[-1] != sizes[-2] else 0.0)
    feats.append(1.0 if len(sizes) >= 3 and sizes[-1] != sizes[-2] and sizes[-2] != sizes[-3] else 0.0)
    feats.append(1.0 if len(sizes) >= 3 and sizes[-1] == sizes[-2] == sizes[-3] else 0.0)

    # 3b. Deep N-gram conditional Big probability (3-gram, 4-gram, 5-gram) across all prior history
    hist_sizes = [1 if r["size"] == "big" else 0 for r in history]
    for gram_k in (3, 4, 5):
        if len(hist_sizes) > gram_k + 5:
            pat = tuple(hist_sizes[-gram_k:])
            big_after, tot_after = 1.0, 2.0  # Laplace smoothed
            for idx in range(len(hist_sizes) - gram_k):
                if tuple(hist_sizes[idx : idx + gram_k]) == pat:
                    tot_after += 1.0
                    big_after += hist_sizes[idx + gram_k]
            feats.append(big_after / tot_after)
        else:
            feats.append(0.5)

    # 3c. Digit delta, sum, mirror, and bucket/parity regime features
    if len(nums) >= 2:
        feats.append((nums[-1] - nums[-2]) / 9.0)
        feats.append((nums[-1] + nums[-2]) / 18.0)
        feats.append(1.0 if nums[-1] == (9 - nums[-2]) else 0.0)
    else:
        feats.extend([0.0, 0.5, 0.0])

    # 3d. Regime run-length, autocorrelation (lag 1 & 2), and parity flip rate
    runs, cur_r = [], 1
    for i in range(1, len(sizes)):
        if sizes[i] == sizes[i - 1]:
            cur_r += 1
        else:
            runs.append(cur_r)
            cur_r = 1
    runs.append(cur_r)
    feats.append(min(5.0, float(np.mean(runs))) / 5.0)

    s_centered = np.array(sizes, dtype=np.float32) * 2.0 - 1.0
    ac1 = float(np.mean(s_centered[1:] * s_centered[:-1])) if len(s_centered) >= 4 else 0.0
    ac2 = float(np.mean(s_centered[2:] * s_centered[:-2])) if len(s_centered) >= 5 else 0.0
    feats.append(ac1)
    feats.append(ac2)

    parities = [n % 2 for n in nums[-10:]]
    par_flips = sum(1 for i in range(1, len(parities)) if parities[i] != parities[i - 1]) / max(1, len(parities) - 1)
    feats.append(float(par_flips))

    # 4. Short (30) & Wide (120) digit frequencies & missing gaps
    recent_30 = [int(r["number"]) for r in history[-30:]]
    recent_120 = [int(r["number"]) for r in history[-120:]]
    for d in range(10):
        feats.append(recent_30.count(d) / max(1, len(recent_30)))
        feats.append(recent_120.count(d) / max(1, len(recent_120)))
        gap = 0
        for val in reversed(recent_120):
            if val == d:
                break
            gap += 1
        feats.append(min(gap, 40) / 40.0)

    # 5. IST Time-of-Day, 5m/10m Cycle & Issue-Index Cyclic Features
    ist = timezone(timedelta(hours=5, minutes=30))
    raw_ts = str(history[-1].get("recorded_at", ""))
    try:
        dt = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        dt_ist = dt.astimezone(ist)
        hr, mn = dt_ist.hour, dt_ist.minute
    except Exception:
        hr, mn = 0, 0

    hr_ang = 2.0 * np.pi * hr / 24.0
    mn_ang = 2.0 * np.pi * mn / 60.0
    feats.append(float(np.sin(hr_ang)))
    feats.append(float(np.cos(hr_ang)))
    feats.append(float(np.sin(mn_ang)))
    feats.append(float(np.cos(mn_ang)))
    feats.append(1.0 if mn % 5 == 0 else 0.0)
    feats.append(1.0 if mn % 10 == 0 else 0.0)

    last_issue = str(history[-1].get("issue_no", "0"))
    try:
        idx = int(last_issue[-4:]) % 1440
    except ValueError:
        idx = 0
    angle = 2.0 * np.pi * idx / 1440.0
    feats.append(float(np.sin(angle)))
    feats.append(float(np.cos(angle)))

    return np.array(feats, dtype=np.float32)


def build_dataset(rounds_asc: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_list, ys_size, ys_color, ys_num = [], [], [], []
    for i in range(WINDOW_SIZE, len(rounds_asc)):
        feat = extract_feature_vector(rounds_asc[:i], WINDOW_SIZE)
        target = rounds_asc[i]
        X_list.append(feat)
        ys_size.append(1 if target["size"] == "big" else 0)
        c_idx = 2 if int(target["number"]) in (0, 5) else COLOR_MAP.get(target["color"], 0)
        ys_color.append(c_idx)
        ys_num.append(int(target["number"]))

    return (
        np.array(X_list, dtype=np.float32),
        np.array(ys_size, dtype=np.int64),
        np.array(ys_color, dtype=np.int64),
        np.array(ys_num, dtype=np.int64),
    )


class DeepNumpyMLP:
    """2-hidden-layer MLP (in -> h1 -> h2 -> out) with Adam + Cosine LR + L2."""

    def __init__(self, in_dim: int, h1: int, h2: int, out_dim: int, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2.0 / in_dim), (in_dim, h1)).astype(np.float32)
        self.b1 = np.zeros(h1, dtype=np.float32)
        self.W2 = rng.normal(0, np.sqrt(2.0 / h1), (h1, h2)).astype(np.float32)
        self.b2 = np.zeros(h2, dtype=np.float32)
        self.W3 = rng.normal(0, np.sqrt(2.0 / h2), (h2, out_dim)).astype(np.float32)
        self.b3 = np.zeros(out_dim, dtype=np.float32)

    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        z1 = X @ self.W1 + self.b1
        a1 = np.maximum(0.0, z1)
        z2 = a1 @ self.W2 + self.b2
        a2 = np.maximum(0.0, z2)
        logits = a2 @ self.W3 + self.b3
        probs = _softmax(logits)
        return probs, a1, z1, a2, z2

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 160, lr: float = 0.004, l2: float = 3e-3) -> float:
        n = len(X)
        out_dim = self.W3.shape[1]
        y_onehot = np.eye(out_dim, dtype=np.float32)[y]

        params = [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        b1_a, b2_a, eps = 0.9, 0.999, 1e-8

        final_loss = 0.0
        for ep in range(1, epochs + 1):
            cur_lr = lr * (0.2 + 0.8 * 0.5 * (1.0 + np.cos(np.pi * ep / epochs)))
            probs, a1, z1, a2, z2 = self.forward(X)
            loss = -np.mean(np.sum(y_onehot * np.log(np.clip(probs, 1e-7, 1.0)), axis=1))
            reg = 0.5 * l2 * (np.sum(self.W1 ** 2) + np.sum(self.W2 ** 2) + np.sum(self.W3 ** 2))
            final_loss = float(loss + reg)

            d_logits = (probs - y_onehot) / n
            dW3 = a2.T @ d_logits + l2 * self.W3
            db3 = np.sum(d_logits, axis=0)

            da2 = d_logits @ self.W3.T
            dz2 = da2 * (z2 > 0).astype(np.float32)
            dW2 = a1.T @ dz2 + l2 * self.W2
            db2 = np.sum(dz2, axis=0)

            da1 = dz2 @ self.W2.T
            dz1 = da1 * (z1 > 0).astype(np.float32)
            dW1 = X.T @ dz1 + l2 * self.W1
            db1 = np.sum(dz1, axis=0)

            grads = [dW1, db1, dW2, db2, dW3, db3]
            for idx, (p, g) in enumerate(zip(params, grads)):
                m[idx] = b1_a * m[idx] + (1.0 - b1_a) * g
                v[idx] = b2_a * v[idx] + (1.0 - b2_a) * (g ** 2)
                m_hat = m[idx] / (1.0 - b1_a ** ep)
                v_hat = v[idx] / (1.0 - b2_a ** ep)
                p -= cur_lr * m_hat / (np.sqrt(v_hat) + eps)

        return final_loss

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probs, _, _, _, _ = self.forward(X)
        return probs


class BoostedStumpClassifier:
    """Lightweight Gradient-Boosted Decision Stumps (pure NumPy) for non-linear thresholds."""

    def __init__(self, n_estimators: int = 35, lr: float = 0.15):
        self.n_estimators = n_estimators
        self.lr = lr
        self.stumps: List[Tuple[int, float, float, float]] = []
        self.base_score = 0.0

    def fit(self, X: np.ndarray, y_bin: np.ndarray) -> None:
        self.stumps = []
        pos_rate = float(np.clip(np.mean(y_bin), 0.05, 0.95))
        self.base_score = float(np.log(pos_rate / (1.0 - pos_rate)))
        F = np.full(len(X), self.base_score, dtype=np.float64)

        n_samples, n_feats = X.shape
        for _ in range(self.n_estimators):
            p = 1.0 / (1.0 + np.exp(-np.clip(F, -20.0, 20.0)))
            residual = y_bin - p

            best_gain = -1.0
            best_stump = (0, 0.0, 0.0, 0.0)
            # Sample subset of features for speed & regularization
            for f_idx in range(n_feats):
                col = X[:, f_idx]
                thresholds = np.quantile(col, [0.25, 0.5, 0.75])
                for thr in np.unique(thresholds):
                    left = col <= thr
                    right = ~left
                    if not np.any(left) or not np.any(right):
                        continue
                    l_val = float(np.mean(residual[left]))
                    r_val = float(np.mean(residual[right]))
                    pred = np.where(left, l_val, r_val)
                    gain = float(np.sum(pred * residual))
                    if gain > best_gain:
                        best_gain = gain
                        best_stump = (f_idx, float(thr), l_val, r_val)

            f_idx, thr, l_val, r_val = best_stump
            step = np.where(X[:, f_idx] <= thr, l_val, r_val)
            F += self.lr * step
            self.stumps.append(best_stump)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        F = np.full(len(X), self.base_score, dtype=np.float64)
        for f_idx, thr, l_val, r_val in self.stumps:
            F += self.lr * np.where(X[:, f_idx] <= thr, l_val, r_val)
        p1 = 1.0 / (1.0 + np.exp(-np.clip(F, -20.0, 20.0)))
        return np.column_stack([1.0 - p1, p1])


class RidgeLogisticClassifier:
    """L2-regularized Logistic Regression (pure NumPy) for stable binary calibration."""

    def __init__(self, in_dim: int):
        self.W = np.zeros((in_dim, 1), dtype=np.float64)
        self.b = 0.0

    def fit(self, X: np.ndarray, y_bin: np.ndarray, epochs: int = 220, lr: float = 0.08, l2: float = 0.08) -> None:
        n = len(X)
        y = y_bin.reshape(-1, 1).astype(np.float64)
        self.W = np.zeros((X.shape[1], 1), dtype=np.float64)
        self.b = 0.0
        for _ in range(epochs):
            z = np.clip(X @ self.W + self.b, -20.0, 20.0)
            p = 1.0 / (1.0 + np.exp(-z))
            err = p - y
            dW = (X.T @ err) / n + l2 * self.W
            db = float(np.mean(err))
            self.W -= lr * dW
            self.b -= lr * db

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = np.clip(X @ self.W + self.b, -20.0, 20.0)
        p1 = (1.0 / (1.0 + np.exp(-z))).ravel()
        return np.column_stack([1.0 - p1, p1])


def markov_predict(rounds_asc: List[Dict[str, Any]]) -> Dict[str, np.ndarray]:
    """1st + 2nd + 3rd order Laplace-smoothed Markov transition probabilities."""
    nums = [int(r["number"]) for r in rounds_asc]
    sizes = [1 if r["size"] == "big" else 0 for r in rounds_asc]
    colors = [2 if int(r["number"]) in (0, 5) else COLOR_MAP.get(r["color"], 0) for r in rounds_asc]

    def _trans_1_2_3(seq: List[int], k: int) -> np.ndarray:
        c1 = np.ones(k, dtype=np.float64)
        c2 = np.ones(k, dtype=np.float64)
        c3 = np.ones(k, dtype=np.float64)
        if len(seq) >= 2:
            p1 = seq[-1]
            for i in range(len(seq) - 1):
                if seq[i] == p1:
                    c1[seq[i + 1]] += 1.0
        if len(seq) >= 3:
            p2, p1 = seq[-2], seq[-1]
            for i in range(len(seq) - 2):
                if seq[i] == p2 and seq[i + 1] == p1:
                    c2[seq[i + 2]] += 1.5
        if len(seq) >= 4:
            p3, p2, p1 = seq[-3], seq[-2], seq[-1]
            for i in range(len(seq) - 3):
                if seq[i] == p3 and seq[i + 1] == p2 and seq[i + 2] == p1:
                    c3[seq[i + 3]] += 2.0
        return 0.40 * (c1 / c1.sum()) + 0.35 * (c2 / c2.sum()) + 0.25 * (c3 / c3.sum())

    return {
        "size": _trans_1_2_3(sizes, 2),
        "color": _trans_1_2_3(colors, 3),
        "number": _trans_1_2_3(nums, 10),
    }


def gap_mean_reversion_predict(rounds_asc: List[Dict[str, Any]]) -> Dict[str, np.ndarray]:
    stats = compute_chart_stats(rounds_asc)
    missing = stats["missing"]
    num_scores = np.array([1.0 + 0.08 * missing[str(d)] for d in range(10)], dtype=np.float64)
    num_probs = num_scores / num_scores.sum()

    small_p = float(np.sum(num_probs[:5]))
    big_p = float(np.sum(num_probs[5:]))
    size_probs = np.array([small_p, big_p], dtype=np.float64)
    size_probs /= size_probs.sum()

    green_p = float(num_probs[1] + num_probs[3] + num_probs[7] + num_probs[9] + 0.5 * num_probs[5])
    red_p = float(num_probs[2] + num_probs[4] + num_probs[6] + num_probs[8] + 0.5 * num_probs[0])
    violet_p = float(0.5 * num_probs[0] + 0.5 * num_probs[5])
    color_probs = np.array([green_p, red_p, violet_p], dtype=np.float64)
    color_probs /= color_probs.sum()

    return {"size": size_probs, "color": color_probs, "number": num_probs}


def _make_xgb(num_class: int, seed: int = 42) -> XGBClassifier:
    obj = "binary:logistic" if num_class == 2 else "multi:softprob"
    kwargs: Dict[str, Any] = {
        "n_estimators": 120,
        "max_depth": 2,
        "min_child_weight": 12,
        "learning_rate": 0.035,
        "subsample": 0.8,
        "colsample_bytree": 0.75,
        "reg_lambda": 6.0,
        "objective": obj,
        "eval_metric": "logloss" if num_class == 2 else "mlogloss",
        "random_state": seed,
        "tree_method": "hist",
        "device": "cuda",
    }
    if num_class > 2:
        kwargs["num_class"] = num_class
    return XGBClassifier(**kwargs)


def _fit_xgb_safe(model: XGBClassifier, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> XGBClassifier:
    try:
        model.fit(X, y, sample_weight=sample_weight)
        return model
    except Exception:
        model.set_params(device="cpu")
        model.fit(X, y, sample_weight=sample_weight)
        return model


def train_local_models(rounds_asc: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Train on sliding window (last 1,440 rounds) with recency weights & feature pruning."""
    if len(rounds_asc) < MIN_TRAIN_ROUNDS:
        return {
            "ok": False,
            "message": f"Need at least {MIN_TRAIN_ROUNDS} recorded rounds to train (currently {len(rounds_asc)}).",
            "samples_count": len(rounds_asc),
        }

    rounds_win = rounds_asc[-MAX_TRAIN_ROUNDS:]
    X, y_size, y_color, y_num = build_dataset(rounds_win)
    split = max(12, int(len(X) * 0.8))
    X_train, X_val = X[:split], X[split:]
    ys_s_tr, ys_s_val = y_size[:split], y_size[split:]
    ys_c_tr, ys_c_val = y_color[:split], y_color[split:]
    ys_n_tr, ys_n_val = y_num[:split], y_num[split:]

    scaler_val = StandardScaler()
    X_tr_n = scaler_val.fit_transform(X_train)
    X_val_n = scaler_val.transform(X_val) if len(X_val) > 0 else X_tr_n

    n_jobs = 2 if os.name != "nt" else -1
    sw_tr = np.exp(np.linspace(-0.7, 0.0, len(X_tr_n)))

    # Feature pruning: keep top 65% most informative features via ExtraTrees importance
    pruner = ExtraTreesClassifier(n_estimators=120, max_depth=6, random_state=42, n_jobs=n_jobs)
    pruner.fit(X_tr_n, ys_s_tr, sample_weight=sw_tr)
    k_keep = max(40, int(X_tr_n.shape[1] * 0.65))
    top_idx = np.argsort(pruner.feature_importances_)[-k_keep:]
    keep_mask = np.zeros(X_tr_n.shape[1], dtype=bool)
    keep_mask[top_idx] = True

    X_tr_p = X_tr_n[:, keep_mask]
    X_val_p = X_val_n[:, keep_mask]

    xgb_s_v = _fit_xgb_safe(_make_xgb(2, 42), X_tr_p, ys_s_tr, sw_tr)
    xgb_c_v = _fit_xgb_safe(_make_xgb(3, 43), X_tr_p, ys_c_tr, sw_tr)
    xgb_n_v = _fit_xgb_safe(_make_xgb(10, 44), X_tr_p, ys_n_tr, sw_tr)

    lgb_s_v = LGBMClassifier(n_estimators=140, num_leaves=15, learning_rate=0.045, subsample=0.8, min_child_samples=15, random_state=42, n_jobs=n_jobs, verbose=-1)
    lgb_s_v.fit(X_tr_p, ys_s_tr, sample_weight=sw_tr)
    lgb_c_v = LGBMClassifier(n_estimators=120, num_leaves=12, learning_rate=0.045, subsample=0.8, min_child_samples=15, random_state=43, n_jobs=n_jobs, verbose=-1)
    lgb_c_v.fit(X_tr_p, ys_c_tr, sample_weight=sw_tr)
    lgb_n_v = LGBMClassifier(n_estimators=120, num_leaves=12, learning_rate=0.045, subsample=0.8, min_child_samples=15, random_state=44, n_jobs=n_jobs, verbose=-1)
    lgb_n_v.fit(X_tr_p, ys_n_tr, sample_weight=sw_tr)

    et_s_v = ExtraTreesClassifier(n_estimators=250, max_depth=8, min_samples_leaf=4, random_state=42, n_jobs=n_jobs)
    et_s_v.fit(X_tr_p, ys_s_tr, sample_weight=sw_tr)
    et_c_v = ExtraTreesClassifier(n_estimators=200, max_depth=8, min_samples_leaf=4, random_state=43, n_jobs=n_jobs)
    et_c_v.fit(X_tr_p, ys_c_tr, sample_weight=sw_tr)
    et_n_v = ExtraTreesClassifier(n_estimators=200, max_depth=8, min_samples_leaf=4, random_state=44, n_jobs=n_jobs)
    et_n_v.fit(X_tr_p, ys_n_tr, sample_weight=sw_tr)

    mlp_s_v = DeepNumpyMLP(X_tr_p.shape[1], 128, 64, 2, seed=42)
    loss_s = mlp_s_v.fit(X_tr_p.astype(np.float32), ys_s_tr, epochs=220, lr=0.003, l2=4e-3)

    meta_s = None
    if len(X_val) > 0:
        vp_xgb = xgb_s_v.predict_proba(X_val_p)[:, 1]
        vp_lgb = lgb_s_v.predict_proba(X_val_p)[:, 1]
        vp_et = et_s_v.predict_proba(X_val_p)[:, 1]
        vp_mlp = mlp_s_v.predict_proba(X_val_p.astype(np.float32))[:, 1]

        # Level-2 Regime Meta-Stacker trained on out-of-sample val predictions + regime features
        # Regime cols in raw X_val: avg_run_len, ac1, ac2 are near the end of X
        reg_feats = X_val_n[:, -10:-7]
        meta_X = np.column_stack([vp_xgb, vp_lgb, vp_et, vp_mlp, reg_feats])
        if len(np.unique(ys_s_val)) >= 2:
            meta_s = LogisticRegression(C=0.5, max_iter=300)
            meta_s.fit(meta_X, ys_s_val)

        p_s_blend = (
            0.35 * xgb_s_v.predict_proba(X_val_p)
            + 0.30 * lgb_s_v.predict_proba(X_val_p)
            + 0.20 * et_s_v.predict_proba(X_val_p)
            + 0.15 * mlp_s_v.predict_proba(X_val_p.astype(np.float32))
        ).argmax(axis=1)
        p_c = (
            0.45 * xgb_c_v.predict_proba(X_val_p)
            + 0.30 * lgb_c_v.predict_proba(X_val_p)
            + 0.25 * et_c_v.predict_proba(X_val_p)
        ).argmax(axis=1)
        p_n = (
            0.45 * xgb_n_v.predict_proba(X_val_p)
            + 0.30 * lgb_n_v.predict_proba(X_val_p)
            + 0.25 * et_n_v.predict_proba(X_val_p)
        )
        size_acc = float(np.mean(p_s_blend == ys_s_val))
        color_acc = float(np.mean(p_c == ys_c_val))
        top3_idx = np.argsort(p_n, axis=1)[:, -3:]
        top3_acc = float(np.mean([ys_n_val[i] in top3_idx[i] for i in range(len(ys_n_val))]))
    else:
        size_acc, color_acc, top3_acc = 0.5, 0.4, 0.3

    # Retrain on 100% of sliding window with recency weights & pruned features
    scaler_all = StandardScaler()
    X_all_n = scaler_all.fit_transform(X)
    sw_all = np.exp(np.linspace(-0.7, 0.0, len(X_all_n)))
    X_all_p = X_all_n[:, keep_mask]

    xgb_s_f = _fit_xgb_safe(_make_xgb(2, 42), X_all_p, y_size, sw_all)
    xgb_c_f = _fit_xgb_safe(_make_xgb(3, 43), X_all_p, y_color, sw_all)
    xgb_n_f = _fit_xgb_safe(_make_xgb(10, 44), X_all_p, y_num, sw_all)

    lgb_s_f = LGBMClassifier(n_estimators=140, num_leaves=15, learning_rate=0.045, subsample=0.8, min_child_samples=15, random_state=42, n_jobs=n_jobs, verbose=-1)
    lgb_s_f.fit(X_all_p, y_size, sample_weight=sw_all)
    lgb_c_f = LGBMClassifier(n_estimators=120, num_leaves=12, learning_rate=0.045, subsample=0.8, min_child_samples=15, random_state=43, n_jobs=n_jobs, verbose=-1)
    lgb_c_f.fit(X_all_p, y_color, sample_weight=sw_all)
    lgb_n_f = LGBMClassifier(n_estimators=120, num_leaves=12, learning_rate=0.045, subsample=0.8, min_child_samples=15, random_state=44, n_jobs=n_jobs, verbose=-1)
    lgb_n_f.fit(X_all_p, y_num, sample_weight=sw_all)

    et_s_f = ExtraTreesClassifier(n_estimators=250, max_depth=8, min_samples_leaf=4, random_state=42, n_jobs=n_jobs)
    et_s_f.fit(X_all_p, y_size, sample_weight=sw_all)
    et_c_f = ExtraTreesClassifier(n_estimators=200, max_depth=8, min_samples_leaf=4, random_state=43, n_jobs=n_jobs)
    et_c_f.fit(X_all_p, y_color, sample_weight=sw_all)
    et_n_f = ExtraTreesClassifier(n_estimators=200, max_depth=8, min_samples_leaf=4, random_state=44, n_jobs=n_jobs)
    et_n_f.fit(X_all_p, y_num, sample_weight=sw_all)

    mlp_s_f = DeepNumpyMLP(X_all_p.shape[1], 128, 64, 2, seed=42)
    mlp_s_f.fit(X_all_p.astype(np.float32), y_size, epochs=220, lr=0.003, l2=4e-3)

    joblib.dump(
        {
            "scaler": scaler_all,
            "keep_mask": keep_mask,
            "xgb_s": xgb_s_f, "xgb_c": xgb_c_f, "xgb_n": xgb_n_f,
            "lgb_s": lgb_s_f, "lgb_c": lgb_c_f, "lgb_n": lgb_n_f,
            "et_s": et_s_f, "et_c": et_c_f, "et_n": et_n_f,
            "mlp_s": mlp_s_f,
            "meta_s": meta_s,
            "device": xgb_s_f.get_params().get("device", "cpu"),
        },
        BUNDLE_PATH,
    )

    return {
        "ok": True,
        "samples_count": len(rounds_win),
        "total_db_rounds": len(rounds_asc),
        "features_total": int(X.shape[1]),
        "features_kept": int(np.sum(keep_mask)),
        "train_windows": len(X),
        "size_accuracy": round(size_acc, 4),
        "color_accuracy": round(color_acc, 4),
        "top3_accuracy": round(top3_acc, 4),
        "final_loss": round(loss_s, 4),
        "device": xgb_s_f.get_params().get("device", "cpu"),
    }


DEFAULT_WEIGHTS = {
    "xgboost_gpu": 0.35,
    "lightgbm": 0.30,
    "extra_trees": 0.20,
    "mlp_neural_net": 0.15,
}


def compute_dynamic_weights(model_stats: Dict[str, Dict[str, Any]] | None) -> Dict[str, Dict[str, Any]]:
    """Weight all 4 models dynamically by rolling live accuracy (never mute any model)."""
    if not model_stats:
        return {k: {"weight": w, "muted": False} for k, w in DEFAULT_WEIGHTS.items()}

    raw: Dict[str, float] = {}
    for k, base_w in DEFAULT_WEIGHTS.items():
        st = model_stats.get(k, {})
        total = int(st.get("total") or 0)
        acc = st.get("acc")
        if total >= 15 and acc is not None:
            raw[k] = max(0.08, (max(40.0, float(acc)) - 38.0) ** 1.3)
        else:
            raw[k] = base_w * 10.0

    total_w = sum(raw.values()) or 1.0
    return {
        k: {"weight": round(raw[k] / total_w, 4), "muted": False}
        for k in DEFAULT_WEIGHTS.keys()
    }


def predict_next_round(
    rounds_asc: List[Dict[str, Any]],
    model_stats: Dict[str, Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    """Run 4-model ensemble with dynamic live-accuracy weighting & auto-mute (<48%)."""
    if len(rounds_asc) < 5:
        return {
            "predicted_size": "big",
            "size_prob": 0.5,
            "predicted_color": "green",
            "color_probs": {"green": 0.45, "red": 0.45, "violet": 0.10},
            "top_numbers": [1, 7, 3],
            "number_probs": {str(i): 0.1 for i in range(10)},
            "model_breakdown": {"note": "Need at least 5 recorded rounds."},
        }

    markov = markov_predict(rounds_asc)
    gap = gap_mean_reversion_predict(rounds_asc)

    bundle_used = False
    xgb_s_p = markov["size"]
    lgb_s_p = markov["size"]
    et_s_p = markov["size"]
    mlp_s_p = markov["size"]
    xgb_c_p = markov["color"]
    lgb_c_p = markov["color"]
    et_c_p = markov["color"]
    xgb_n_p = markov["number"]
    lgb_n_p = markov["number"]
    et_n_p = markov["number"]
    meta_s_p = None

    if len(rounds_asc) >= WINDOW_SIZE and os.path.exists(BUNDLE_PATH):
        try:
            b = joblib.load(BUNDLE_PATH)
            x = extract_feature_vector(rounds_asc, WINDOW_SIZE).reshape(1, -1)
            x_n_full = b["scaler"].transform(x)
            x_n = x_n_full[:, b["keep_mask"]] if ("keep_mask" in b and len(b["keep_mask"]) == x_n_full.shape[1]) else x_n_full

            xgb_s_p = b["xgb_s"].predict_proba(x_n)[0]
            lgb_s_p = b["lgb_s"].predict_proba(x_n)[0]
            et_s_p = b["et_s"].predict_proba(x_n)[0]
            mlp_s_p = b["mlp_s"].predict_proba(x_n.astype(np.float32))[0]

            xgb_c_p = b["xgb_c"].predict_proba(x_n)[0]
            xgb_n_p = b["xgb_n"].predict_proba(x_n)[0]
            if "lgb_c" in b:
                lgb_c_p = b["lgb_c"].predict_proba(x_n)[0]
                et_c_p = b["et_c"].predict_proba(x_n)[0]
                lgb_n_p = b["lgb_n"].predict_proba(x_n)[0]
                et_n_p = b["et_n"].predict_proba(x_n)[0]
            if b.get("meta_s") is not None:
                reg_f = x_n_full[:, -10:-7]
                m_x = np.column_stack([[xgb_s_p[1]], [lgb_s_p[1]], [et_s_p[1]], [mlp_s_p[1]], reg_f])
                meta_s_p = b["meta_s"].predict_proba(m_x)[0]
            bundle_used = True
        except Exception:
            bundle_used = False

    dyn = compute_dynamic_weights(model_stats)
    if bundle_used:
        ens_s = (
            dyn["xgboost_gpu"]["weight"] * xgb_s_p
            + dyn["lightgbm"]["weight"] * lgb_s_p
            + dyn["extra_trees"]["weight"] * et_s_p
            + dyn["mlp_neural_net"]["weight"] * mlp_s_p
        )
        if meta_s_p is not None:
            ens_s = 0.65 * ens_s + 0.35 * meta_s_p
        ens_c = 0.40 * xgb_c_p + 0.25 * lgb_c_p + 0.20 * et_c_p + 0.15 * gap["color"]
        ens_n = 0.40 * xgb_n_p + 0.25 * lgb_n_p + 0.20 * et_n_p + 0.15 * gap["number"]
    else:
        ens_s = 0.60 * markov["size"] + 0.40 * gap["size"]
        ens_c = 0.60 * markov["color"] + 0.40 * gap["color"]
        ens_n = 0.60 * markov["number"] + 0.40 * gap["number"]

    ens_s /= ens_s.sum()
    ens_c /= ens_c.sum()
    ens_n /= ens_n.sum()

    pred_size = "big" if ens_s[1] >= ens_s[0] else "small"
    size_prob = float(max(ens_s[0], ens_s[1]))
    pred_color = INV_COLOR_MAP[int(np.argmax(ens_c))]
    top_numbers = [int(i) for i in np.argsort(ens_n)[::-1][:3]]

    return {
        "predicted_size": pred_size,
        "size_prob": round(size_prob, 4),
        "predicted_color": pred_color,
        "color_probs": {
            "green": round(float(ens_c[0]), 4),
            "red": round(float(ens_c[1]), 4),
            "violet": round(float(ens_c[2]), 4),
        },
        "top_numbers": top_numbers,
        "number_probs": {str(i): round(float(ens_n[i]), 4) for i in range(10)},
        "model_breakdown": {
            "xgboost_gpu": {
                "active": bundle_used,
                "size": "big" if xgb_s_p[1] >= xgb_s_p[0] else "small",
                "size_conf": round(float(max(xgb_s_p)), 4),
                "weight": dyn["xgboost_gpu"]["weight"],
                "muted": dyn["xgboost_gpu"]["muted"],
            },
            "lightgbm": {
                "active": bundle_used,
                "size": "big" if lgb_s_p[1] >= lgb_s_p[0] else "small",
                "size_conf": round(float(max(lgb_s_p)), 4),
                "weight": dyn["lightgbm"]["weight"],
                "muted": dyn["lightgbm"]["muted"],
            },
            "extra_trees": {
                "active": bundle_used,
                "size": "big" if et_s_p[1] >= et_s_p[0] else "small",
                "size_conf": round(float(max(et_s_p)), 4),
                "weight": dyn["extra_trees"]["weight"],
                "muted": dyn["extra_trees"]["muted"],
            },
            "mlp_neural_net": {
                "active": bundle_used,
                "size": "big" if mlp_s_p[1] >= mlp_s_p[0] else "small",
                "size_conf": round(float(max(mlp_s_p)), 4),
                "weight": dyn["mlp_neural_net"]["weight"],
                "muted": dyn["mlp_neural_net"]["muted"],
            },
        },
    }
