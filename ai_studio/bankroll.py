"""AI Bankroll & Bet Planner (Kelly / Risk-Managed Stake Sizing + Skip Filter)."""
from typing import Any, Dict


WINGO_NET_ODDS = 0.96  # 2x payout minus 2% platform fee -> +0.96x net profit on stake


def compute_bet_plan(
    current_balance: float,
    target_balance: float,
    stop_loss: float,
    min_confidence: float,
    strategy: str,
    prediction: Dict[str, Any],
    consecutive_losses: int = 0,
) -> Dict[str, Any]:
    """Decide BET vs SKIP, stake amount (in Rs), and expected profit based on AI edge."""
    if current_balance < 1.0:
        return {
            "action": "LOSS",
            "pick": "NONE",
            "stake": 0.0,
            "expected_profit": 0.0,
            "consensus": "0/4",
            "reason": f"Balance (₹{current_balance:.2f}) < ₹1.00 — LOSS.",
        }

    if current_balance >= target_balance:
        return {
            "action": "TARGET_HIT",
            "pick": "NONE",
            "stake": 0.0,
            "expected_profit": 0.0,
            "consensus": "4/4",
            "reason": f"Target reached! Balance ₹{current_balance:.2f} >= Target ₹{target_balance:.2f}.",
        }

    pick = str(prediction.get("predicted_size", "big")).lower()
    prob = float(prediction.get("size_prob", 0.5))
    mb = prediction.get("model_breakdown", {})

    # Count active models agreeing + check minimum per-model margin (>= 54%)
    votes = 0
    total_models = 0
    min_model_conf = 1.0
    for key in ("xgboost_gpu", "lightgbm", "extra_trees", "mlp_neural_net"):
        m = mb.get(key)
        if isinstance(m, dict) and "size" in m and not m.get("muted", False):
            total_models += 1
            if m["size"] == pick:
                votes += 1
            min_model_conf = min(min_model_conf, float(m.get("size_conf", 0.5)))
    consensus_str = f"{votes}/{max(1, total_models)}"

    if strategy == "auto":
        effective_min_conf = 55.0 if total_models >= 3 else 52.5
    else:
        effective_min_conf = min_confidence

    if prob * 100.0 < effective_min_conf:
        return {
            "action": "SKIP",
            "pick": pick,
            "stake": 0.0,
            "expected_profit": 0.0,
            "consensus": consensus_str,
            "reason": f"Selective Filter: Confidence {prob*100:.1f}% < {effective_min_conf:.0f}% ({consensus_str} active) — SKIP.",
        }

    if strategy == "auto" and total_models >= 2 and min_model_conf < 0.54:
        return {
            "action": "SKIP",
            "pick": pick,
            "stake": 0.0,
            "expected_profit": 0.0,
            "consensus": consensus_str,
            "reason": f"Per-Model Margin Filter: Weakest model at {min_model_conf*100:.1f}% (<54%) — SKIP.",
        }

    if total_models >= 2 and votes < total_models:
        return {
            "action": "SKIP",
            "pick": pick,
            "stake": 0.0,
            "expected_profit": 0.0,
            "consensus": consensus_str,
            "reason": f"Selective Filter: Need unanimous active consensus ({consensus_str} on {pick.upper()}) — SKIP.",
        }

    # Stake sizing
    remaining_to_target = max(1.0, target_balance - current_balance)
    max_risk_cap = max(1.0, current_balance * 0.25)

    if strategy == "flat":
        raw_stake = max(1.0, round(current_balance * 0.10))
    elif strategy == "recovery":
        base = max(1.0, round(current_balance * 0.08))
        mult = min(2.25, 1.5 ** min(consecutive_losses, 2))
        raw_stake = round(base * mult)
    else:
        # Quarter-Kelly criterion: f* = (b*p - q) / b
        q = 1.0 - prob
        kelly_f = max(0.0, (WINGO_NET_ODDS * prob - q) / WINGO_NET_ODDS)
        quarter_kelly = kelly_f * 0.35
        raw_stake = max(1.0, round(current_balance * min(0.20, max(0.05, quarter_kelly))))

    stake = float(min(raw_stake, max_risk_cap, current_balance))
    # Don't over-bet past what's needed to hit target
    needed_stake = round(remaining_to_target / WINGO_NET_ODDS, 2)
    if needed_stake >= 1.0 and stake > needed_stake + 1.0:
        stake = float(max(1.0, round(needed_stake)))

    stake = float(max(1, int(round(stake))))
    if stake > current_balance:
        stake = float(int(current_balance))

    exp_profit = round(stake * WINGO_NET_ODDS, 2)
    return {
        "action": "BET",
        "pick": pick,
        "stake": stake,
        "expected_profit": exp_profit,
        "consensus": consensus_str,
        "reason": f"{consensus_str} models agree on {pick.upper()} ({prob*100:.1f}%). Stake ₹{int(stake)} ({strategy}).",
    }


def compute_number_bet_plan(
    current_balance: float,
    target_balance: float,
    stop_loss: float,
    prediction: Dict[str, Any],
) -> Dict[str, Any]:
    """AI Bet Planner for Number (0-9) betting at 9x (8.82x net after 2% fee)."""
    if current_balance < 2.0:
        return {
            "action": "LOSS",
            "pick": "NONE",
            "stake": 0.0,
            "expected_profit": 0.0,
            "consensus": "0%",
            "reason": f"Balance (₹{current_balance:.2f}) < ₹2.00 minimum — LOSS.",
        }
    if current_balance >= target_balance:
        return {
            "action": "TARGET_HIT",
            "pick": "NONE",
            "stake": 0.0,
            "expected_profit": 0.0,
            "consensus": "100%",
            "reason": f"Target reached! Balance ₹{current_balance:.2f} >= Target ₹{target_balance:.2f}.",
        }

    num_probs = prediction.get("number_probs", {})
    top_nums = prediction.get("top_numbers", [])
    if len(top_nums) < 3:
        return {
            "action": "SKIP",
            "pick": "NONE",
            "stake": 0.0,
            "expected_profit": 0.0,
            "consensus": "0%",
            "reason": "Waiting for digit probabilities.",
        }

    p_top2 = sum(float(num_probs.get(str(d), 0.1)) for d in top_nums[:2])
    p_top3 = sum(float(num_probs.get(str(d), 0.1)) for d in top_nums[:3])

    if p_top2 >= 0.225 and current_balance >= 2.0:
        chosen = top_nums[:2]
        comb_p = p_top2
        label = f"Top-2 ({comb_p*100:.1f}%)"
    elif p_top3 >= 0.335 and current_balance >= 3.0:
        chosen = top_nums[:3]
        comb_p = p_top3
        label = f"Top-3 ({comb_p*100:.1f}%)"
    else:
        return {
            "action": "SKIP",
            "pick": ",".join(map(str, top_nums[:2])),
            "stake": 0.0,
            "expected_profit": 0.0,
            "consensus": f"{p_top2*100:.1f}%",
            "reason": f"Number Filter: Top-2 {p_top2*100:.1f}% (<22.5%) & Top-3 {p_top3*100:.1f}% (<33.5%) — SKIP.",
        }

    k = len(chosen)
    per_num = max(1, int(round(current_balance * 0.04)))
    if per_num * k > current_balance * 0.25:
        per_num = max(1, int((current_balance * 0.25) // k))
    total_stake = float(per_num * k)
    if total_stake > current_balance:
        per_num = 1
        total_stake = float(k)

    exp_profit = round(per_num * 8.82 - total_stake, 2)
    pick_str = ",".join(map(str, chosen))
    return {
        "action": "BET",
        "pick": pick_str,
        "stake": total_stake,
        "expected_profit": exp_profit,
        "consensus": label,
        "reason": f"{label} edge on [{pick_str}]. Bet ₹{per_num} each (Total ₹{int(total_stake)} → +₹{exp_profit} if hit).",
    }


def compute_color_bet_plan(
    current_balance: float,
    target_balance: float,
    stop_loss: float,
    prediction: Dict[str, Any],
) -> Dict[str, Any]:
    """AI Bet Planner for Color (Green/Red 2x, Violet 4.5x)."""
    if current_balance < 1.0:
        return {
            "action": "LOSS",
            "pick": "NONE",
            "stake": 0.0,
            "expected_profit": 0.0,
            "consensus": "0%",
            "reason": f"Balance (₹{current_balance:.2f}) < ₹1.00 — LOSS.",
        }
    if current_balance >= target_balance:
        return {
            "action": "TARGET_HIT",
            "pick": "NONE",
            "stake": 0.0,
            "expected_profit": 0.0,
            "consensus": "100%",
            "reason": f"Target reached! Balance ₹{current_balance:.2f} >= Target ₹{target_balance:.2f}.",
        }

    c_probs = prediction.get("color_probs", {})
    g_p = float(c_probs.get("green", 0.45))
    r_p = float(c_probs.get("red", 0.45))
    v_p = float(c_probs.get("violet", 0.10))

    if v_p >= 0.25:
        pick, prob, mult = "violet", v_p, 3.41
    elif g_p >= r_p and g_p >= 0.52:
        pick, prob, mult = "green", g_p, 0.96
    elif r_p > g_p and r_p >= 0.52:
        pick, prob, mult = "red", r_p, 0.96
    else:
        best_c = "green" if g_p >= r_p else "red"
        best_p = max(g_p, r_p)
        return {
            "action": "SKIP",
            "pick": best_c,
            "stake": 0.0,
            "expected_profit": 0.0,
            "consensus": f"{best_p*100:.1f}%",
            "reason": f"Color Filter: {best_c.upper()} {best_p*100:.1f}% (<52%) & Violet {v_p*100:.1f}% (<25%) — SKIP.",
        }

    stake = float(max(1, min(int(current_balance), max(1, round(current_balance * 0.08)))))
    exp_profit = round(stake * mult, 2)
    return {
        "action": "BET",
        "pick": pick,
        "stake": stake,
        "expected_profit": exp_profit,
        "consensus": f"{prob*100:.1f}%",
        "reason": f"Color edge on {pick.upper()} ({prob*100:.1f}%). Stake ₹{int(stake)} (expected +₹{exp_profit}).",
    }
