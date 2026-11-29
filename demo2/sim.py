"""Simulated bank account + per-account (personalised) anomaly detector.

The detector is an Isolation Forest fitted ONLY on the simulated account's own
outgoing history, so "unusual" means "unusual for this user".  It is a concept demo
of AI personalisation; it is NOT the model evaluated in Chapter 2 (that one is trained
on the ULB dataset), and no accuracy claim is made for it.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import compat  # noqa: F401  (must come before scikit-learn; see compat.py)
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

MERCHANTS = ["Highlands Coffee", "Circle K", "GrabFood", "Bach Hoa Xanh", "Cinema", "Bus ticket", "Phuc Long", "Shopee"]
PAYEES = {"Mom (family)": "Vietcombank ••4455", "Landlord (rent)": "MB Bank ••9012", "Friend An": "Techcombank ••7788"}
MIN_HISTORY = 20  # outgoing payments needed before the personalised model is fitted
FEATURE_NAMES = ["log_amount", "balance_share", "hour_sin", "hour_cos", "log_hours_since_last",
                 "tx_last_24h", "new_payee", "is_transfer"]


# ---- payee profile: closeness slider + short scam-risk questionnaire (heuristic rules, not a validated instrument)
FLAG_QUESTIONS = [
    ("q_chat", "I only got the account number from a chat, message or social media", 0.15),
    ("q_urgent", "They are pressuring me to pay urgently or to keep it secret", 0.25),
    ("q_promise", "They promised profit, a prize, a refund, a job or a loan if I pay first", 0.30),
    ("q_prepay", "I am paying for goods or services upfront and cannot verify the seller", 0.15),
    ("q_impersonate", "They claim to be a bank, the police, a company or an official I have not verified", 0.35),
]
PROTECT_QUESTIONS = [
    ("q_met", "I have met this person face to face", 0.15),
    ("q_identity", "I know their real full name and where they live or work", 0.10),
]


# ---- payee history scan: what a bank could see about the receiving account (SIMULATED data)
ARCHETYPES = {
    "Established person": dict(age=(800, 3000), inc=(3, 12), senders=(2, 6), passthru=(0.0, 0.10), night=(0.0, 0.10), rnd=(0.2, 0.5), complaints=(0, 0), unver=(0, 0), closed=(0.0, 0.15)),
    "Small business": dict(age=(300, 2000), inc=(60, 300), senders=(40, 200), passthru=(0.05, 0.25), night=(0.0, 0.10), rnd=(0.1, 0.3), complaints=(0, 0), unver=(0, 1), closed=(0.0, 0.10)),
    "Newly opened personal account": dict(age=(5, 25), inc=(0, 3), senders=(0, 2), passthru=(0.0, 0.10), night=(0.0, 0.10), rnd=(0.2, 0.5), complaints=(0, 0), unver=(0, 0), closed=(0.0, 0.15)),
    "New account, rapid pass-through": dict(age=(3, 25), inc=(25, 80), senders=(20, 70), passthru=(0.70, 0.95), night=(0.30, 0.60), rnd=(0.6, 0.9), complaints=(0, 1), unver=(0, 2), closed=(0.2, 0.5)),
    "Reported for scams": dict(age=(20, 200), inc=(15, 60), senders=(10, 50), passthru=(0.40, 0.80), night=(0.20, 0.50), rnd=(0.5, 0.8), complaints=(3, 12), unver=(0, 3), closed=(0.1, 0.4)),
    # adversarial cases (what an attacker might try)
    "Innocent account hit by fake reports": dict(age=(800, 3000), inc=(20, 80), senders=(30, 90), passthru=(0.0, 0.10), night=(0.0, 0.10), rnd=(0.6, 0.9), complaints=(0, 0), unver=(8, 25), closed=(0.0, 0.15)),
    "Aged account farmed by a bot network": dict(age=(700, 1500), inc=(40, 120), senders=(8, 25), passthru=(0.05, 0.20), night=(0.05, 0.25), rnd=(0.5, 0.8), complaints=(0, 0), unver=(0, 0), closed=(0.80, 0.95)),
}
SIM_CHOICES = ["Auto (from the account number)"] + list(ARCHETYPES)
_AUTO_MIX = [("Established person", 0.55), ("Small business", 0.20), ("Newly opened personal account", 0.10),
             ("New account, rapid pass-through", 0.08), ("Reported for scams", 0.07)]


def _seed(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def scan_account(account_id: str, archetype: str | None = None) -> dict:
    """Return the history signals of an account and a transparent risk score (0..1).

    In this demo the account's history is generated (deterministic per account number, or forced via `archetype`).
    A real bank could only use data it is allowed to see, such as its own network and shared fraud reports."""
    rng = np.random.default_rng(_seed(account_id.strip().lower()))
    if not archetype or archetype.startswith("Auto"):
        u, acc = rng.random(), 0.0
        for name, w in _AUTO_MIX:
            acc += w
            if u <= acc:
                archetype = name
                break
        else:
            archetype = _AUTO_MIX[0][0]
    a = ARCHETYPES[archetype]
    age = int(rng.integers(a["age"][0], a["age"][1] + 1))
    inc = int(rng.integers(a["inc"][0], a["inc"][1] + 1))
    senders = min(inc, int(rng.integers(a["senders"][0], a["senders"][1] + 1)))
    passthru = float(rng.uniform(*a["passthru"]))
    night = float(rng.uniform(*a["night"]))
    rnd = float(rng.uniform(*a["rnd"]))
    complaints = int(rng.integers(a["complaints"][0], a["complaints"][1] + 1))
    unver = int(rng.integers(a["unver"][0], a["unver"][1] + 1))
    closed = float(rng.uniform(*a["closed"]))
    return scan_from_stats(age, senders, passthru, night, rnd, complaints, unver, closed, archetype)


SOFT_CAP = 0.45   # without corroborating behaviour, soft signals alone can never push an account to High


def scan_from_stats(age: int, senders: int, passthru: float, night: float, rnd: float, complaints: int,
                    unverified: int = 0, closed: float = 0.0, archetype: str = "Entered manually") -> dict:
    """Score a receiving account from its history signals (shares are 0..1).  Used for generated and typed-in histories.

    Anti-manipulation rules:
      * `complaints` counts only reports from verified, unrelated customers; `unverified` (new, linked or unverifiable
        reporters) count at a low weight, so a crowd of fake accounts cannot frame an innocent account.
      * Soft signals (many senders, night activity, round amounts, unverified reports) cannot alone push the score above
        SOFT_CAP; a hard signal (pass-through pattern or 3+ verified reports) is needed to reach High.
      * Account age earns trust only if the account also trades outside a small closed group, so accounts 'aged' by bots
        trading among themselves do not get the established-account discount."""
    rows, risk, protect = [], 0.0, 0.0
    hard = False

    def add(signal, value, weight, status):
        nonlocal risk
        risk += weight
        rows.append(dict(Signal=signal, Value=value, Status=status))

    closed_loop = closed >= 0.6
    if age < 30:
        add("Account age", f"{age} days", 0.25, "🔴 very new")
    elif age < 90:
        add("Account age", f"{age} days", 0.10, "🟡 fairly new")
    elif age >= 730 and closed_loop:
        add("Account age", f"{age} days", 0.0, "🟡 old, but age earns no trust (closed group)")
    else:
        add("Account age", f"{age} days", 0.0, "🟢 established")
        if age >= 730:
            protect += 0.10
    if senders >= 15 and age < 180:
        add("Different senders (last 30 days)", f"{senders}", 0.15, "🟡 many unrelated senders into a young account")
    else:
        add("Different senders (last 30 days)", f"{senders}", 0.0, "🟢 normal")
    if passthru >= 0.6:
        hard = True
        add("Incoming money forwarded within 1 hour", f"{passthru:.0%}", 0.35, "🔴 pass-through pattern")
    else:
        add("Incoming money forwarded within 1 hour", f"{passthru:.0%}", 0.0, "🟢 normal")
    if night >= 0.4:
        add("Activity between 00:00 and 05:00", f"{night:.0%}", 0.10, "🟡 mostly at night")
    else:
        add("Activity between 00:00 and 05:00", f"{night:.0%}", 0.0, "🟢 normal")
    if rnd >= 0.7:
        add("Round-number amounts", f"{rnd:.0%}", 0.05, "🟡 mostly round amounts")
    else:
        add("Round-number amounts", f"{rnd:.0%}", 0.0, "🟢 normal")
    if closed_loop:
        add("Money exchanged inside a small closed group", f"{closed:.0%}", 0.25, "🟡 mostly a closed circle (possible farmed accounts)")
    else:
        add("Money exchanged inside a small closed group", f"{closed:.0%}", 0.0, "🟢 trades widely")
    if complaints >= 3:
        hard = True
        add("Scam reports from verified, unrelated customers", f"{complaints}", 0.50, "🔴 repeatedly reported")
    elif complaints >= 1:
        add("Scam reports from verified, unrelated customers", f"{complaints}", 0.30, "🟡 reported")
    else:
        add("Scam reports from verified, unrelated customers", "0", 0.0, "🟢 none")
    if unverified >= 1:
        add("Reports from unverified or linked accounts (low weight)", f"{unverified}", min(0.05 * unverified, 0.15),
            "🟡 counted at low weight")
    else:
        add("Reports from unverified or linked accounts (low weight)", "0", 0.0, "🟢 none")
    if not hard and risk > SOFT_CAP:
        risk = SOFT_CAP
        rows.append(dict(Signal="Corroboration check", Value="only soft signals",
                         Status="ℹ️ no pass-through pattern or verified reports: capped at Medium"))
    scan_risk = float(np.clip(risk, 0.0, 1.0))
    findings = [f"{r['Signal'].lower()} {r['Value']} ({r['Status'].split(' ', 1)[1]})" for r in rows if not r["Status"].startswith("🟢")]
    return dict(archetype=archetype, rows=rows, scan_risk=scan_risk, protect=protect, findings=findings,
                verdict="Low" if scan_risk < 0.25 else ("Medium" if scan_risk < 0.6 else "High"))


def make_profile(closeness: int, answers: dict, scan: dict | None = None) -> dict:
    """closeness 0 (stranger) .. 10 (family).  rf = red-flag score (questions + history scan), pr = overall payee risk (0..1)."""
    t = closeness / 10.0
    flags = [(q, w) for q, _, w in FLAG_QUESTIONS if answers.get(q)]
    prot = [(q, w) for q, _, w in PROTECT_QUESTIONS if answers.get(q)]
    scan_risk = scan["scan_risk"] if scan else 0.0
    rf = float(np.clip(sum(w for _, w in flags) + scan_risk, 0.0, 1.0))
    protect = sum(w for _, w in prot) + (scan["protect"] if scan else 0.0)
    pr = float(np.clip(0.7 * (1 - t) + rf - protect, 0.0, 1.0))
    texts = {q: txt for q, txt, _ in FLAG_QUESTIONS}
    return dict(closeness=int(closeness), t=t, rf=rf, pr=pr, answers=dict(answers), scan=scan,
                flags=[texts[q] for q, _ in flags])


DEFAULT_PROFILES = {
    name: make_profile(c, {"q_met": True, "q_identity": True}, scan_account(PAYEES[name], "Established person"))
    for name, c in {"Mom (family)": 10, "Landlord (rent)": 7, "Friend An": 8}.items()
}


NO_PROFILE = make_profile(0, {})   # a payee you have not described: treated as a stranger with no red flags


def risk_label(pr: float) -> str:
    return "Low" if pr < 0.34 else ("Medium" if pr < 0.67 else "High")


def materiality(amount: float, a0: float, a1: float) -> float:
    """Share of the risk that matters for this amount: floor 0.1 at/below a0, full 1.0 at/above a1 (log scale)."""
    a1 = max(a1, a0 * 1.5)
    return float(np.clip(math.log(max(amount, 1.0) / a0) / math.log(a1 / a0), 0.1, 1.0))


def _round_k(x: float) -> int:
    return int(round(x / 1000.0) * 1000)


def generate_history(seed: int, days: int, start_balance: int, typical_spend: int, end_day: datetime) -> pd.DataFrame:
    """Create `days` days of plausible student-style activity ending the day before `end_day`."""
    rng = np.random.default_rng(seed)
    start = end_day - timedelta(days=days)
    rows, seen, balance = [], set(), float(start_balance)
    for d in range(days):
        day = start + timedelta(days=d)
        ev = []
        for _ in range(min(int(rng.poisson(2.5)), 6)):
            hour = rng.normal(12, 2.5) if rng.random() < 0.5 else rng.normal(19, 2.0)
            hour = float(np.clip(hour, 7, 22.5))
            amt = max(10_000, _round_k(rng.lognormal(math.log(typical_spend), 0.6)))
            ev.append((day + timedelta(hours=hour), "purchase", str(rng.choice(MERCHANTS)), amt))
        if day.weekday() == 6:
            ev.append((day + timedelta(hours=10, minutes=int(rng.integers(0, 40))), "transfer", "Mom (family)", 500_000))
        if day.day == 1:
            ev.append((day + timedelta(hours=9, minutes=int(rng.integers(0, 40))), "transfer", "Landlord (rent)", 2_500_000))
        if day.day in (1, 15):
            ev.append((day + timedelta(hours=8, minutes=int(rng.integers(0, 40))), "deposit", "Allowance / salary", 5_000_000))
        if rng.random() < 0.08:
            ev.append((day + timedelta(hours=float(rng.uniform(12, 21))), "transfer", "Friend An",
                       int(rng.choice([100_000, 200_000, 300_000]))))
        for ts, kind, party, amt in sorted(ev, key=lambda e: e[0]):
            if kind != "deposit" and amt > balance:
                continue
            before = balance
            balance = balance + amt if kind == "deposit" else balance - amt
            new = int(kind == "transfer" and party not in seen)
            if kind == "transfer":
                seen.add(party)
            rows.append(dict(time=pd.Timestamp(ts).floor("min"), kind=kind, party=party, amount=amt,
                             new_payee=new, balance_before=before, balance_after=balance))
    return pd.DataFrame(rows)


def row_features(times: np.ndarray, kinds: np.ndarray, ts: pd.Timestamp, amount: float, kind: str,
                 new_payee: int, balance_before: float) -> np.ndarray:
    hours_since = (ts - pd.Timestamp(times[-1])).total_seconds() / 3600 if len(times) else 24.0
    recent = (times > np.datetime64(ts - pd.Timedelta(hours=24))) & (kinds != "deposit")
    h = ts.hour + ts.minute / 60
    return np.array([
        math.log1p(amount),
        min(amount / max(balance_before, 1.0), 1.5),
        math.sin(2 * math.pi * h / 24), math.cos(2 * math.pi * h / 24),
        math.log1p(min(max(hours_since, 0.0), 168.0)),
        float(recent.sum()),
        float(new_payee),
        float(kind == "transfer"),
    ])


def history_matrix(ledger: pd.DataFrame) -> np.ndarray:
    times, kinds = ledger["time"].values, ledger["kind"].values
    X = []
    for i, r in enumerate(ledger.itertuples(index=False)):
        if r.kind == "deposit":
            continue
        X.append(row_features(times[:i], kinds[:i], r.time, r.amount, r.kind, r.new_payee, r.balance_before))
    return np.array(X)


@dataclass
class Detector:
    iso: IsolationForest
    hist_scores: np.ndarray
    out: pd.DataFrame
    lo: float = 0.0
    hi: float = 1.0
    count24_p95: float = 0.0
    hour_hist: np.ndarray = field(default_factory=lambda: np.zeros(24))


def fit_detector(ledger: pd.DataFrame) -> Detector | None:
    X = history_matrix(ledger)
    if len(X) < MIN_HISTORY:
        return None  # not enough history yet: cold start
    iso = IsolationForest(n_estimators=200, random_state=42, contamination="auto").fit(X)
    out = ledger[ledger.kind != "deposit"]
    hh = np.bincount(out.time.dt.hour, minlength=24).astype(float)
    hs = -iso.score_samples(X)
    return Detector(iso, hs, out, float(np.median(hs)), float(hs.max()), float(np.percentile(X[:, 5], 95)),
                    hh / max(hh.sum(), 1))


def assess(det: Detector, ledger: pd.DataFrame, ts: pd.Timestamp, amount: float, kind: str, party: str,
           new_payee: int, balance_before: float, profile: dict | None = None,
           a0: float = 20_000, a1: float = 1_000_000) -> dict:
    x = row_features(ledger["time"].values, ledger["kind"].values, ts, amount, kind, new_payee, balance_before)
    a = float(-det.iso.score_samples(x.reshape(1, -1))[0])
    # 0 = as ordinary as your typical payment, 1 = as unusual as the most unusual thing in your history
    risk = float(np.clip((a - det.lo) / max(det.hi - det.lo, 1e-6), 0.0, 1.5))
    out = det.out
    reasons = []
    ref_med = None
    if kind == "transfer" and party in set(out.party):
        ref = out[out.party == party].amount
        label = f"your usual transfers to {party}"
    else:
        ref = out[out.kind == kind].amount if (out.kind == kind).any() else out.amount
        label = f"your usual {kind}"
    # Safety net for thin or uniform histories: the forest cannot see jumps in features that never varied,
    # so also score how many times bigger the payment is than the usual amount (30x -> 1.0).
    ref_med = float(ref.median()) if len(ref) else (float(out.amount.median()) if len(out) else None)
    if ref_med:
        risk = max(risk, float(np.clip(math.log(max(amount / ref_med, 1.0)) / math.log(30.0), 0.0, 1.2)))
    routine = False
    if kind == "transfer" and party in set(out.party):
        past = out[out.party == party].amount
        if len(past) >= 2 and 0.5 * float(past.median()) <= amount <= 1.5 * float(past.median()):
            routine = True
            risk *= 0.6
            reasons.append(f"✅ **Matches your routine**: you have sent a similar amount to {party} {len(past)} times before (risk reduced).")
    if len(ref) and amount >= 4 * float(ref.median()):
        reasons.append(f"Amount is **{amount / float(ref.median()):.1f}×** {label} (median {ref.median():,.0f}).")
    if x[1] >= 0.30:
        reasons.append(f"Uses **{x[1]:.0%}** of your current balance.")
    if new_payee:
        reasons.append("**First-time payee**: you have never sent money to this account before.")
    near = sum(det.hour_hist[(ts.hour + k) % 24] for k in (-1, 0, 1))
    if near < 0.03:
        reasons.append(f"**Unusual time** ({ts:%H:%M}): only {near:.0%} of your past payments happen around this hour.")
    if x[5] > max(det.count24_p95, 3):
        reasons.append(f"**{int(x[5])} payments in the last 24h**, more than your usual (up to {det.count24_p95:.0f}).")
    # Only alert when we can explain why: if size, payee, timing and speed are all ordinary, a high forest score
    # is usually just noise from a thin history, so keep it below the default alert level.
    if not [r for r in reasons if not r.startswith("✅")] and ref_med and amount < 2 * ref_med:
        risk = min(risk, 0.5)
    base = risk
    # --- payee profile: closeness and reported red flags scale the behavioural risk (0.85x ... 1.3x)
    fp, rf, pr_val = 1.0, 0.0, 0.0
    if kind == "transfer":
        prof = profile or NO_PROFILE
        rf, pr_val = prof["rf"], prof["pr"]
        fp = 0.85 + 0.45 * prof["pr"]
        risk = risk * fp
        if profile is None:
            reasons.append("ℹ️ No profile for this payee: treated as a stranger. Add them as a payee to describe how well you know them.")
        elif prof["t"] <= 0.3:
            reasons.append(f"Payee closeness is low (**{prof['closeness']}/10**).")
        elif prof["t"] >= 0.6 and rf == 0:
            reasons.append(f"✅ Close contact (**{prof['closeness']}/10**): risk scaled down.")
        sc = prof.get("scan")
        if sc and sc["findings"]:
            reasons.append("🔍 **Payee history scan:** " + "; ".join(sc["findings"]) + ".")
        elif sc and sc["protect"] > 0 and not prof["flags"]:
            reasons.append("✅ **Payee history scan:** long-established account, nothing suspicious.")
        if prof["flags"]:
            reasons.append("🚩 **Red flags you reported:** " + "; ".join(f.lower() for f in prof["flags"]) + ".")
    # --- amount at stake: small payments carry little risk unless the payee looks like a scam
    m = materiality(amount, a0, a1)
    m_eff = m + (1 - m) * rf
    risk = float(np.clip(risk * m_eff, 0.0, 1.5))
    if m_eff < 0.7:
        reasons.append(f"✅ **Small amount** ({amount:,.0f} ₫): risk scaled to {m_eff:.0%} because little money is at stake.")
    return dict(risk=risk, pr=pr_val, rf=rf, base=base, fp=fp, m=m, m_eff=m_eff, score=a, routine=routine, reasons=reasons, features=dict(zip(FEATURE_NAMES, x.round(3))))
