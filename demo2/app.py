"""Unit 16 demo: AI-driven error prevention in mobile banking.
Tab 1 simulates a bank account with a personalised anomaly detector.
Tabs 2-4 show the ULB-dataset models used to answer RQ1.
Run:  py -m streamlit run app.py
"""
from datetime import datetime, timedelta, date
import random
import re
import time
from pathlib import Path

import compat  # noqa: F401  (must come before scikit-learn; see compat.py)
import joblib
import numpy as np
import pandas as pd
import streamlit as st

import sim

BASE = Path(__file__).parent
st.set_page_config(page_title="AI Error Prevention Demo", page_icon="🛡️", layout="wide")
ss = st.session_state


def vnd(x: float) -> str:
    return f"{x:,.0f} ₫"


# ------------------------------------------------------------------ loading (ULB models)
@st.cache_resource
def load_models():
    return (joblib.load(BASE / "models" / "random_forest.pkl"),
            joblib.load(BASE / "models" / "isolation_forest.pkl"),
            joblib.load(BASE / "models" / "scaler.pkl"))


@st.cache_data
def load_data():
    return (pd.read_csv(BASE / "data" / "demo_samples.csv"),
            pd.read_csv(BASE / "data" / "model_comparison.csv"),
            pd.read_csv(BASE / "data" / "feature_importance.csv", index_col=0)["importance"])


rf, iso_ulb, scaler = load_models()
samples, comp, importance = load_data()
FEATURES = [c for c in samples.columns if c not in ("TxID", "Class")]
TOP = list(importance.head(5).index)
raw = samples.copy()
raw[["Time", "Amount"]] = scaler.inverse_transform(samples[["Time", "Amount"]])
raw["Amount"] = raw["Amount"].clip(lower=0)
raw["Time"] = raw["Time"].clip(lower=0)


# ------------------------------------------------------------------ simulator state helpers
def ceil15(ts: pd.Timestamp) -> pd.Timestamp:
    return ts.ceil("15min")


def bounds():
    lo = ss.ledger.time.iloc[-1]
    return lo.to_pydatetime(), (lo + pd.Timedelta(days=30)).to_pydatetime()


def set_when(dt: datetime):
    ss.f_date, ss.f_time = dt.date(), dt.time().replace(second=0, microsecond=0)


def slot(hour: float) -> datetime:
    """Next time (on a 15-min grid) at the given hour that is not before the earliest allowed time."""
    lo, hi = bounds()
    cand = pd.Timestamp(lo).normalize() + pd.Timedelta(hours=hour)
    if cand <= pd.Timestamp(lo):
        cand += pd.Timedelta(days=1)
    return cand.to_pydatetime()


def balance() -> float:
    return float(ss.ledger.balance_after.iloc[-1])


def empty_ledger(balance_amt: float) -> pd.DataFrame:
    t0 = pd.Timestamp(datetime.combine(date.today(), datetime.min.time()) - timedelta(days=1, hours=-8))
    return pd.DataFrame([dict(time=t0, kind="deposit", party="Opening balance", amount=balance_amt, new_payee=0,
                              balance_before=0.0, balance_after=float(balance_amt), note="opening")])


def init_account(seed, days, start_balance, typical, mode="generated"):
    end_day = datetime.combine(date.today(), datetime.min.time())
    if mode == "generated":
        ss.ledger = sim.generate_history(int(seed), int(days), int(start_balance), int(typical), end_day)
        ss.ledger["note"] = "history"
    else:
        ss.ledger = empty_ledger(float(start_balance))
    ss.det = sim.fit_detector(ss.ledger)
    ss.stage, ss.pending, ss.msg = "form", None, None
    ss.cnt = dict(alerts=0, hard=0, cancelled=0, held=0, steps=0, auto=0)
    ss.log = []
    ss.contacts = {k: dict(v, account=sim.PAYEES[k]) for k, v in sim.DEFAULT_PROFILES.items()}
    ss.f_kind, ss.f_amount, ss.f_payee, ss.f_merchant = "Purchase", 50_000, list(sim.PAYEES)[0], sim.MERCHANTS[0]
    ss.f_acct, ss.f_sim = "0912 345 678", sim.SIM_CHOICES[0]
    set_when(slot(9.0))


def set_scenario(kind, amount, when_hour, payee=None, merchant=None, acct=None, simtype=None):
    ss.f_kind = kind
    ss.f_amount = int(amount)
    if payee:
        ss.f_payee = payee
    if merchant:
        ss.f_merchant = merchant
    if acct:
        ss.f_acct = acct
    if simtype:
        ss.f_sim = simtype
        ss.f_hsrc = HIST_SOURCES[0]
    set_when(slot(when_hour))
    ss.stage, ss.pending = "form", None


OTHER_LABEL = "Other account (enter account number)"


def sc_coffee():  set_scenario("Purchase", 45_000, 8.5, merchant="Highlands Coffee")
def sc_dinner():  set_scenario("Purchase", 180_000, 19.5, merchant="GrabFood")
def sc_rent():    set_scenario("Transfer", 2_500_000, 9.0, payee="Landlord (rent)")
def sc_drain():   set_scenario("Transfer", round(0.85 * balance(), -3), 3.25, payee=OTHER_LABEL, acct="0987 654 321", simtype="New account, rapid pass-through")
def sc_small():   set_scenario("Transfer", 10_000, 15.0, payee=OTHER_LABEL, acct="0912 345 678", simtype="Established person")
def sc_scam():    set_scenario("Transfer", 200_000, 22.5, payee=OTHER_LABEL, acct="0777 123 456", simtype="Reported for scams")
def sc_friend():  set_scenario("Transfer", round(0.85 * balance(), -3), 14.0, payee="Friend An")
def sc_salary():  set_scenario("Deposit", 5_000_000, 8.0)


def create_account():
    mode = "generated" if ss.s_mode.startswith("Generated") else "empty"
    init_account(ss.s_seed, ss.s_days, ss.s_bal, ss.s_typ, mode)


HIST_DEFAULTS = dict(age=800, senders=4, pass_=5, night=3, rnd=30, compl=0, unver=0, closed=5)
HIST_SOURCES = ["Preset account type", "Enter history manually"]


def hist_defaults(prefix):
    for k, v in HIST_DEFAULTS.items():
        ss[f"{prefix}_h_{k}"] = v
    ss[f"{prefix}_hsrc"] = HIST_SOURCES[0]


def _manual_scan(prefix):
    g = lambda k: ss[f"{prefix}_h_{k}"]
    return sim.scan_from_stats(int(g("age")), int(g("senders")), g("pass_") / 100, g("night") / 100, g("rnd") / 100,
                               int(g("compl")), int(g("unver")), g("closed") / 100)


def history_inputs(prefix, preset_key, on_change=None):
    """Choose how the receiving account's (simulated) history is defined. Returns a scan dict for manual entry, else None."""
    for k, v in HIST_DEFAULTS.items():
        ss.setdefault(f"{prefix}_h_{k}", v)
    ss.setdefault(f"{prefix}_hsrc", HIST_SOURCES[0])
    src = st.radio("Account history (simulated)", HIST_SOURCES, key=f"{prefix}_hsrc", horizontal=True, on_change=on_change)
    if src == HIST_SOURCES[0]:
        st.selectbox("Account type", sim.SIM_CHOICES, key=preset_key, on_change=on_change,
                     help="In a real system the history comes from bank data. Here it is simulated, so you choose it.")
        return None
    c1, c2 = st.columns(2)
    c1.number_input("Account age (days)", 0, 20_000, step=10, key=f"{prefix}_h_age", on_change=on_change)
    c2.number_input("Different senders, last 30 days", 0, 1_000, key=f"{prefix}_h_senders", on_change=on_change)
    c1.number_input("% incoming forwarded within 1 hour", 0, 100, key=f"{prefix}_h_pass_", on_change=on_change)
    c2.number_input("% activity between 00:00 and 05:00", 0, 100, key=f"{prefix}_h_night", on_change=on_change)
    c1.number_input("% round-number amounts", 0, 100, key=f"{prefix}_h_rnd", on_change=on_change)
    c2.number_input("Scam reports from verified, unrelated customers", 0, 100, key=f"{prefix}_h_compl", on_change=on_change)
    c1.number_input("Reports from unverified / linked accounts", 0, 1_000, key=f"{prefix}_h_unver", on_change=on_change,
                    help="New, linked or unverifiable reporters count at low weight (anti-abuse).")
    c2.number_input("% of money exchanged inside a small closed group", 0, 100, key=f"{prefix}_h_closed", on_change=on_change,
                    help="High values suggest accounts that trade only with each other (possible bot-farmed accounts).")
    return _manual_scan(prefix)


def save_payee():
    name = ss.np_name.strip()
    if not name:
        ss.np_msg = ("error", "Enter a name for the payee.")
        return
    answers = {q: bool(ss.get(f"np_{q}", False)) for q, _, _ in sim.FLAG_QUESTIONS + sim.PROTECT_QUESTIONS}
    acct = ss.np_acct.strip() or name
    if ss.np_hsrc == HIST_SOURCES[1]:
        scan = _manual_scan("np")
    else:
        scan = sim.scan_account(acct, ss.np_sim)
    prof = sim.make_profile(int(ss.np_close), answers, scan)
    ss.contacts[name] = dict(prof, account=(ss.np_acct.strip() or "Bank account"))
    ss.np_msg = ("success", f"Saved **{name}**. History scan: {scan['verdict']} risk. Overall payee risk {sim.risk_label(prof['pr'])} ({prof['pr']:.2f}).")
    ss.f_kind, ss.f_payee = "Transfer", name
    ss.stage, ss.pending = "form", None
    ss.np_name, ss.np_acct, ss.np_close, ss.np_sim = "", "", 3, sim.SIM_CHOICES[0]
    hist_defaults("np")
    for q, _, _ in sim.FLAG_QUESTIONS + sim.PROTECT_QUESTIONS:
        ss[f"np_{q}"] = False


def remove_payee(name):
    ss.contacts.pop(name, None)
    if ss.get("f_payee") == name:
        ss.f_payee = list(ss.contacts)[0] if ss.contacts else OTHER_LABEL
    reset_flow()


def clear_history():
    """Wipe all transactions but keep the current balance; the AI has to learn again from zero."""
    ss.ledger = empty_ledger(balance())
    ss.det = None
    ss.stage, ss.pending, ss.msg = "form", None, None
    ss.cnt = dict(alerts=0, hard=0, cancelled=0, held=0, steps=0, auto=0)
    ss.log = []
    set_when(slot(9.0))


def reset_flow():
    ss.stage, ss.pending = "form", None


def apply_tx(p: dict, note: str):
    bal = balance()
    after = bal + p["amount"] if p["kind"] == "deposit" else bal - p["amount"]
    row = dict(time=pd.Timestamp(p["when"]), kind=p["kind"], party=p["party"], amount=p["amount"],
               new_payee=p["new_payee"], balance_before=bal, balance_after=after, note=note)
    ss.ledger = pd.concat([ss.ledger, pd.DataFrame([row])], ignore_index=True)
    ss.det = sim.fit_detector(ss.ledger)          # the model keeps learning from accepted activity
    ss.reset_when = float(pd.Timestamp(p["when"]).hour + 1)   # applied on the next run, before the slider is drawn
    ss.stage, ss.pending = "form", None


@st.fragment(run_every=1)
def cooling_fragment():
    """Live countdown; only this block reruns every second."""
    remaining = ss.hold_until - time.time()
    total = max(ss.get("hold_total", 1.0), 1.0)
    if remaining > 0:
        st.progress(min(max(1 - remaining / total, 0.0), 1.0), text=f"⏳ Cooling-off: {int(remaining) + 1}s remaining")
    else:
        st.progress(1.0, text="✅ Cooling-off finished")
        if not ss.get("hold_done"):
            ss.hold_done = True
            st.rerun()


# ------------------------------------------------------------------ page
st.title("🛡️ AI-driven error prevention in mobile banking")
st.caption("Demo for Unit 16 Computing Research Project. Educational use only; this is not a real bank.")

tab_sim, tab_lab, tab_fric, tab_cmp = st.tabs(
    ["1. Bank simulator (personalisation)", "2. Dataset lab (ULB model)", "3. Friction trade-off", "4. Model comparison"])

# ================================================================== TAB 1: simulator
with tab_sim:
    if "ledger" not in ss:
        init_account(7, 90, 8_000_000, 60_000)

    with st.expander("ℹ️ How this simulator works (and what it is not)"):
        st.markdown(
            "- The account starts with ~90 days of **generated** everyday activity (coffee, food, weekly transfer to Mom, monthly rent, allowance).\n"
            "- An **Isolation Forest is fitted on this account's own outgoing history**, so 'unusual' means *unusual for this user*. "
            "It uses amount, share of balance, time of day, time since last payment, payments in the last 24h, first-time payee and payment type.\n"
            "- **Risk index:** 0 = as ordinary as a typical payment, 1 = as unusual as the most unusual thing in the history. "
            "Transfers matching a known payee and usual amount get a 'routine' discount.\n"
            "- **Payee history scan:** for every transfer the account's history is scanned automatically (age, unrelated senders, money passed on within an hour, night activity, round amounts, scam reports). "
            "In this demo that history is generated; you can choose the account type to see the effect. Optional closeness and safety questions add to it (heuristic, not validated). "
            "Established, close contacts scale the risk down (x0.85); strangers and red flags scale it up (up to x1.3).\n"
            "- **Amount at stake:** small payments carry little risk (down to 10% at the 'negligible' amount), "
            "unless the payee has red flags, which keep part of the risk even for small amounts.\n"
            "- **Hard stop:** a transfer with a very high risk index to an untrusted payee (and a large amount, or strong scam red flags) is blocked "
            "behind a cooling-off wait, a scam question, re-typing the amount and payee name, a trusted-channel check and an SMS code. "
            "Answering 'Yes' to the scam question sends it to bank review. Thresholds are adjustable.\n"
            "- Accepted payments are added to the history and the model is refitted, so it keeps learning. With an empty or cleared history the AI is in a **learning phase** until it has seen "
            f"{sim.MIN_HISTORY} payments.\n"
            "- This personalised detector is a **concept demo**. It is a different model from the Random Forest evaluated on the ULB dataset (tabs 2-4, RQ1), "
            "and no accuracy claim is made for it. The history is synthetic.")

    with st.expander("⚙️ Account settings (create a new simulated account)"):
        a1, a2, a3, a4 = st.columns(4)
        a1.number_input("Random seed", 0, 9999, 7, key="s_seed")
        a2.number_input("History (days)", 30, 180, 90, step=10, key="s_days")
        a3.number_input("Opening balance (₫)", 1_000_000, 100_000_000, 8_000_000, step=1_000_000, key="s_bal")
        a4.number_input("Typical small spend (₫)", 20_000, 300_000, 60_000, step=10_000, key="s_typ")
        st.radio("Starting history", ["Generated (AI is personalised from day one)", "Empty (build the history yourself; the AI learns as you go)"], key="s_mode")
        st.button("Create / reset account (also resets the activity table and log)", on_click=create_account)

    if ss.get("reset_when") is not None:
        set_when(slot(ss.reset_when % 24))
        ss.reset_when = None
    lo, hi = bounds()
    if not (lo.date() <= ss.f_date <= hi.date()):
        set_when(slot(9.0))

    left, right = st.columns([1, 1.15], gap="large")

    # ------------------------------ left: build a transaction
    with left:
        st.subheader("Create a transaction")
        st.markdown("**Quick scenarios**")
        b = st.columns(3)
        b[0].button("☕ Morning coffee", on_click=sc_coffee, width="stretch")
        b[1].button("🍜 Dinner 180k", on_click=sc_dinner, width="stretch")
        b[2].button("🏠 Pay rent", on_click=sc_rent, width="stretch")
        b = st.columns(3)
        b[0].button("🚨 Drain balance, 3am, stranger", on_click=sc_drain, width="stretch")
        b[1].button("💸 Drain balance to friend", on_click=sc_friend, width="stretch")
        b[2].button("💰 Salary arrives", on_click=sc_salary, width="stretch")
        b = st.columns(2)
        b[0].button("🪙 10k to a stranger", on_click=sc_small, width="stretch")
        b[1].button("🕵️ 200k to a scam-reported account", on_click=sc_scam, width="stretch",
                    help="Transfer to an account whose (simulated) history shows scam reports and pass-through activity.")

        kind_ui = st.radio("Type", ["Purchase", "Transfer", "Deposit"], key="f_kind", horizontal=True, on_change=reset_flow)
        kind = kind_ui.lower()
        new_payee, party, profile = 0, "", None
        if kind == "purchase":
            party = st.selectbox("Merchant", sim.MERCHANTS, key="f_merchant", on_change=reset_flow)
        elif kind == "transfer":
            choice = st.selectbox("Send to", list(ss.contacts) + [OTHER_LABEL], key="f_payee", on_change=reset_flow)
            if choice == OTHER_LABEL:
                acct = st.text_input("Account number", key="f_acct", on_change=reset_flow)
                manual = history_inputs("f", "f_sim", on_change=reset_flow)
                party = f"Account {acct.strip() or '(blank)'}"
                profile = sim.make_profile(0, {}, manual if manual else sim.scan_account(acct or "blank", ss.f_sim))
                st.caption("Not a saved payee: treated as a stranger, but the account's history is scanned automatically.")
            else:
                party = choice
                profile = ss.contacts.get(choice)
                st.caption(f"{profile['account']} · closeness {profile['closeness']}/10 · payee risk "
                           f"**{sim.risk_label(profile['pr'])}**")
                if choice not in sim.PAYEES:
                    st.button("Remove this payee", on_click=remove_payee, args=(choice,))
            new_payee = int(party not in set(ss.ledger.party))
            if new_payee:
                st.caption("First time you send money to this payee.")
            scan = profile["scan"] if profile else None
            if scan:
                with st.expander(f"🔍 Payee history scan: {scan['verdict']} risk", expanded=scan["scan_risk"] >= 0.25):
                    st.dataframe(pd.DataFrame(scan["rows"]), width="stretch", hide_index=True)
                    st.caption("Account type (demo): " + scan["archetype"] + ". Scanned automatically, no questions needed. "
                               "A real bank could only use data it is allowed to see, such as its own network and shared fraud reports.")
        else:
            party = "Allowance / salary"
            st.caption("Incoming deposits are recorded but not risk-scored.")
        amount = st.number_input("Amount (₫)", min_value=1_000, max_value=200_000_000, step=10_000, key="f_amount", on_change=reset_flow)
        d1, d2 = st.columns(2)
        d_val = d1.date_input("Date", min_value=lo.date(), max_value=hi.date(), key="f_date", format="DD/MM/YYYY", on_change=reset_flow)
        t_val = d2.time_input("Time (24h, any minute)", key="f_time", step=60, on_change=reset_flow)
        when = datetime.combine(d_val, t_val)
        time_invalid = pd.Timestamp(when) <= pd.Timestamp(lo)
        if time_invalid:
            st.error(f"Date and time must be after the last activity ({lo:%d/%m/%Y %H:%M}).")
        with st.expander("👥 Add a payee"):
            st.text_input("Payee name", key="np_name", placeholder="e.g. Seller on Facebook")
            st.text_input("Account number / bank", key="np_acct")
            ss.setdefault("np_close", 3)
            st.slider("How close are you to this person? (optional)", 0, 10, key="np_close",
                      help="0 = complete stranger, 10 = close family")
            ss.setdefault("np_sim", sim.SIM_CHOICES[0])
            history_inputs("np", "np_sim")
            with st.expander("Optional: tell us more (safety questions)"):
                for q, txt, _ in sim.PROTECT_QUESTIONS:
                    st.checkbox(txt, key=f"np_{q}")
                for q, txt, _ in sim.FLAG_QUESTIONS:
                    st.checkbox(txt, key=f"np_{q}")
            st.button("Save payee", on_click=save_payee)
            if ss.get("np_msg"):
                getattr(st, ss.np_msg[0])(ss.np_msg[1])
        cutoff = st.slider("Bank alert sensitivity (alert if risk index ≥)", 0.30, 1.20, 0.60, 0.05, key="f_cut", on_change=reset_flow,
                           help="Lower = more alerts (more security, more friction). Higher = fewer alerts.")
        a0 = st.number_input("Amounts at or below this are negligible (₫)", 1_000, 500_000, 20_000, step=5_000, key="f_a0", on_change=reset_flow,
                             help="Risk is scaled down to 10% at this amount.")
        a1 = st.number_input("Amounts at or above this carry full risk (₫)", 100_000, 50_000_000, 1_000_000, step=100_000, key="f_a1", on_change=reset_flow)
        with st.expander("🛑 Hard-stop settings (extreme-risk transfers)"):
            st.number_input("Hard stop if risk index ≥", 0.5, 1.5, 0.90, 0.05, key="f_hardcut", on_change=reset_flow)
            st.number_input("…and the amount is at least (₫)", 100_000, 100_000_000, 3_000_000, step=500_000, key="f_hardamt",
                            on_change=reset_flow, help="Transfers to a payee with 2+ strong scam red flags are also hard-stopped at any amount.")
            st.number_input("Cooling-off wait (seconds, demo)", 3, 120, 20, key="f_cool",
                            help="Real banks may hold such a transfer for hours; shortened here for demonstration.")

    # ------------------------------ live assessment
    bal = balance()
    insufficient = kind != "deposit" and amount > bal
    n_out = int((ss.ledger.kind != "deposit").sum())
    if kind != "deposit" and not insufficient and not time_invalid and ss.det is not None:
        res = sim.assess(ss.det, ss.ledger, pd.Timestamp(when), float(amount), kind, party, new_payee, bal,
                         profile=profile, a0=a0, a1=a1)
    else:
        res = None
    flagged = bool(res and res["risk"] >= cutoff)
    hard = bool(flagged and kind == "transfer" and res["pr"] >= 0.5 and res["risk"] >= ss.f_hardcut
                and (amount >= ss.f_hardamt or res["rf"] >= 0.5))

    # ------------------------------ right: bank app
    with right:
        st.subheader("📱 Bank app")
        with st.container(border=True):
            c1, c2, c3 = st.columns(3)
            c1.metric("Balance", vnd(bal))
            c2.metric("Last activity", f"{ss.ledger.time.iloc[-1]:%d/%m %H:%M}")
            c3.metric("Payments in history", n_out)
            st.markdown("---")

            if ss.stage == "form":
                st.markdown("**Live AI preview** (updates as you change the form)")
                if insufficient:
                    st.error(f"Insufficient balance: {vnd(amount)} is more than {vnd(bal)}.")
                elif time_invalid:
                    st.warning("Fix the date and time to continue.")
                elif kind == "deposit":
                    st.info("Deposit: no risk check needed.")
                elif ss.det is None:
                    st.info(f"🧠 **Learning phase.** The AI needs at least {sim.MIN_HISTORY} past payments to learn your habits "
                            f"({n_out}/{sim.MIN_HISTORY}). Until then payments go through without a risk check.")
                    st.progress(min(n_out / sim.MIN_HISTORY, 1.0), text="History collected")
                else:
                    st.progress(min(res["risk"], 1.0), text=f"Risk index {res['risk']:.2f}  (alert at {cutoff:.2f})")
                    if hard:
                        st.error("🛑 **HARD STOP.** Extreme risk: the AI would hold this transfer behind a cooling-off wait and extra proof.")
                    else:
                        (st.error if flagged else st.success)(
                            "⚠️ The AI would challenge this payment" if flagged else "✅ The AI would let this payment through")
                    for r in res["reasons"]:
                        st.markdown(f"- {r}")
                    if kind != "deposit":
                        st.caption(f"Score = behaviour {res['base']:.2f} × payee factor {res['fp']:.2f} × amount factor {res['m_eff']:.2f} "
                                   f"= {res['risk']:.2f}")
                    if not res["reasons"]:
                        st.caption("Nothing about this payment stands out against your history.")
                if st.button("Confirm transaction", type="primary", width="stretch", disabled=insufficient or time_invalid):
                    digits = re.sub(r"\D", "", party)[-4:] if party.startswith("Account ") else ""
                    p = dict(kind=kind, party=party, amount=float(amount), when=when, new_payee=new_payee,
                             confirm_value=digits or party, confirm_label=("last 4 digits of the account number" if digits else "payee name"),
                             risk=res["risk"] if res else None, reasons=res["reasons"] if res else [])
                    entry = dict(time=f"{when:%d/%m %H:%M}", payment=f"{kind}: {party}", amount=amount,
                                 risk=None if res is None else round(res["risk"], 2))
                    if res is not None and flagged:
                        ss.pending = p
                        ss.cnt["alerts"] += 1
                        ss.log.append(entry)
                        if hard:
                            ss.cnt["hard"] += 1
                            entry["outcome"] = "hard stop"
                            ss.hold_total = float(ss.f_cool)
                            ss.hold_until = time.time() + ss.hold_total
                            ss.hard_otp = f"{random.randint(0, 999999):06d}"
                            ss.hold_done = False
                            ss.stage = "hard"
                        else:
                            entry["outcome"] = "alert"
                            ss.stage = "challenge"
                    else:
                        entry["outcome"] = "allowed"
                        ss.log.append(entry)
                        ss.cnt["auto"] += kind != "deposit"
                        apply_tx(p, "allowed")
                        ss.msg = ("success", f"{kind.title()} of {vnd(amount)} completed. No extra checks were needed.")
                    st.rerun()

            elif ss.stage == "challenge":
                p = ss.pending
                st.error(f"⚠️ **Are you sure?** {vnd(p['amount'])} to **{p['party']}** looks unusual for you "
                         f"(risk index {p['risk']:.2f}).")
                for r in p["reasons"]:
                    st.markdown(f"- {r}")
                c1, c2 = st.columns(2)
                if c1.button("Cancel transfer", width="stretch"):
                    ss.cnt["cancelled"] += 1
                    ss.log[-1]["outcome"] = "cancelled by user"
                    ss.msg = ("success", "Payment cancelled. Nothing was sent. If this was a scam or a wrong payee, the error was prevented.")
                    reset_flow()
                    st.rerun()
                if c2.button("It's me, verify", width="stretch"):
                    ss.stage = "biometric"
                    st.rerun()

            elif ss.stage == "hard":
                p = ss.pending
                st.error(f"🛑 **HIGH-RISK TRANSFER BLOCKED FOR YOUR PROTECTION**  \n{vnd(p['amount'])} to **{p['party']}** "
                         f"(risk index {p['risk']:.2f}). We strongly recommend you **cancel**.")
                for r in p["reasons"]:
                    st.markdown(f"- {r}")
                st.markdown("**To continue anyway, complete every check:**")
                remaining = ss.hold_until - time.time()
                cooling_fragment()
                if remaining > 0 and st.button("⏭ Skip waiting (demo only)"):
                    ss.hold_until = time.time()
                    st.rerun()
                q = st.radio("Did someone ask you to make this transfer, or tell you it is urgent, secret or a 'safe account'?",
                             ["Select…", "No", "Yes"], key="hard_q", horizontal=True)
                if q == "Yes":
                    st.error("That is the most common scam pattern. Real banks and police never ask you to move money to a 'safe account'. "
                             "The bank would hold this transfer and call you on your registered number.")
                    if st.button("Hold transfer for bank review", type="primary", width="stretch"):
                        ss.cnt["held"] += 1
                        ss.log[-1]["outcome"] = "held for bank review"
                        ss.msg = ("warning", "Transfer held for bank review. Nothing was sent.")
                        reset_flow()
                        st.rerun()
                amt_txt = st.text_input("Re-type the amount in digits (e.g. 3000000)", key="hard_amt")
                name_txt = st.text_input(f"Type the {p['confirm_label']}: {p['confirm_value']}", key="hard_name")
                cb = st.checkbox("I confirmed this payee through a phone number or channel I already trusted (not the message that asked for the money).",
                                 key="hard_cb")
                st.info(f"📩 Simulated SMS code: **{ss.hard_otp}**")
                otp = st.text_input("Enter the SMS code", key="hard_otp_in")
                checks = {
                    "Waited for the cooling-off period": ss.hold_until - time.time() <= 0,
                    "Answered the scam question with 'No'": q == "No",
                    "Re-typed the amount correctly": amt_txt.replace(",", "").replace(".", "").replace(" ", "") == str(int(p["amount"])),
                    "Typed the payee confirmation correctly": name_txt.strip().lower() == p["confirm_value"].lower(),
                    "Confirmed the payee through a trusted channel": cb,
                    "Entered the SMS code": otp.strip() == ss.hard_otp,
                }
                st.caption("  ·  ".join(("✅ " if ok else "⬜ ") + label for label, ok in checks.items()))
                c1, c2 = st.columns(2)
                if c1.button("Cancel transfer", width="stretch"):
                    ss.cnt["cancelled"] += 1
                    ss.log[-1]["outcome"] = "cancelled by user (after hard stop)"
                    ss.msg = ("success", "Transfer cancelled. Nothing was sent. The hard stop gave you time to reconsider.")
                    reset_flow()
                    st.rerun()
                if c2.button("Send transfer", type="primary", width="stretch", disabled=not all(checks.values())):
                    ss.cnt["steps"] += len(checks)
                    ss.log[-1]["outcome"] = "sent after hard stop"
                    apply_tx(p, "hard-verified")
                    ss.msg = ("warning", f"Transfer sent after the hard-stop checks ({len(checks)} extra steps and a {int(ss.hold_total)}s wait). "
                                         "This is the friction cost of protecting a very risky payment.")
                    st.rerun()

            elif ss.stage == "biometric":
                st.info("🔐 Simulated biometric check (fingerprint or face). This extra step is the **friction** cost of the alert.")
                if st.button("Verify (simulated)", width="stretch", type="primary"):
                    ss.cnt["steps"] += 1
                    ss.log[-1]["outcome"] = "verified, then sent"
                    apply_tx(ss.pending, "verified")
                    ss.msg = ("warning", "Payment sent after the extra security check (one extra step for the user).")
                    st.rerun()

            if ss.stage == "form" and ss.msg:
                getattr(st, ss.msg[0])(ss.msg[1])

        k = st.columns(3)
        k[0].metric("Auto-approved", ss.cnt["auto"])
        k[1].metric("Alerts (of which hard stops)", f"{ss.cnt['alerts']} ({ss.cnt['hard']})")
        k[2].metric("Cancelled after alert", ss.cnt["cancelled"])
        k = st.columns(2)
        k[0].metric("Held for bank review", ss.cnt["held"])
        k[1].metric("Extra verification steps", ss.cnt["steps"])

    st.markdown("### Account activity")
    st.button("🗑 Clear transaction history (keep balance, AI starts learning again)", on_click=clear_history)
    g1, g2 = st.columns([1.2, 1])
    with g1:
        show = ss.ledger.tail(15).iloc[::-1].copy()
        show["Time"] = show.time.dt.strftime("%d/%m %H:%M")
        show["Amount"] = np.where(show.kind == "deposit", show.amount, -show.amount).astype(int)
        st.dataframe(show[["Time", "kind", "party", "Amount", "balance_after", "note"]].rename(
            columns={"kind": "Type", "party": "Party", "balance_after": "Balance after", "note": "Status"}),
            width="stretch", hide_index=True)
    with g2:
        st.line_chart(ss.ledger.set_index("time")["balance_after"], height=260)
    if ss.log:
        st.markdown("**Assessment log (this session)**")
        st.dataframe(pd.DataFrame(ss.log).rename(columns={"time": "When", "payment": "Payment", "amount": "Amount (₫)",
                                                         "risk": "Risk index", "outcome": "Outcome"}),
                     width="stretch", hide_index=True)

# ================================================================== TAB 2: ULB dataset lab
with tab_lab:
    st.subheader("Dataset lab: Random Forest on real transaction features")
    st.write("Pick a real transaction from the ULB test set (the models never saw it in training) and adjust the signals "
             "the Random Forest relies on most. V1-V28 are anonymised PCA features, so they have no everyday meaning.")
    ss.setdefault("lab_seed", 0)
    ss.setdefault("lab_stage", "form")
    l, r = st.columns([1, 1.2], gap="large")
    with l:
        kind2 = st.radio("Sample type", ["Random", "Normal only", "Fraud only"], horizontal=True, key="lab_kind")
        pool = samples if kind2 == "Random" else samples[samples.Class == (1 if kind2 == "Fraud only" else 0)]
        if st.button("🎲 Pick another transaction"):
            ss.lab_seed += 1
        base_tx = pool.sample(1, random_state=ss.lab_seed + len(pool)).iloc[0]
        tid = base_tx.TxID
        base_raw = raw[raw.TxID == tid].iloc[0]
        values = base_tx[FEATURES].astype(float).to_dict()
        amt_hi = float(raw.Amount.quantile(0.99))
        amt = st.slider("Amount", 0.0, amt_hi, float(min(base_raw.Amount, amt_hi)), key=f"amt_{tid}")
        hrs = st.slider("Time since first transaction (hours)", 0.0, 48.0, float(base_raw.Time / 3600), key=f"time_{tid}")
        for f in TOP:
            lo_, hi_ = float(samples[f].quantile(0.01)), float(samples[f].quantile(0.99))
            values[f] = st.slider(f"{f} (importance {importance[f]:.0%})", lo_, hi_, float(np.clip(base_tx[f], lo_, hi_)), key=f"{f}_{tid}")
        scv = scaler.transform(pd.DataFrame({"Time": [hrs * 3600], "Amount": [amt]}))[0]
        values["Time"], values["Amount"] = float(scv[0]), float(scv[1])
        thr = st.slider("Alert threshold", 0.05, 0.95, 0.50, 0.05)
    X = pd.DataFrame([values])[FEATURES].astype(float)
    p_rf = float(rf.predict_proba(X)[0, 1])
    iso_flag = int(iso_ulb.predict(X)[0] == -1)
    with r:
        with st.container(border=True):
            st.markdown(f"##### Transaction `{tid}`")
            (st.error if p_rf >= thr else st.success)("⚠️ Are you sure? Unusual transfer." if p_rf >= thr else "✅ Looks normal.")
            m = st.columns(3)
            m[0].metric("Random Forest fraud probability", f"{p_rf:.1%}")
            m[1].metric("Isolation Forest (ULB)", "Anomaly" if iso_flag else "Normal")
            m[2].metric("Ground-truth label", "Fraud" if base_tx.Class else "Normal")
            st.progress(min(p_rf, 1.0), text=f"Fraud probability vs threshold {thr:.0%}")
            truth, pred = int(base_tx.Class), p_rf >= thr
            st.info({(1, True): "True positive: fraud caught.", (0, True): "False positive: genuine payment challenged (friction).",
                     (1, False): "False negative: fraud missed.", (0, False): "True negative: genuine payment passed."}[(truth, pred)])

# ================================================================== TAB 3: friction trade-off
with tab_fric:
    st.subheader("Security vs convenience")
    st.write("Lowering the threshold catches more fraud (higher recall) but challenges more genuine payments (more friction). "
             "This links RQ1 (model performance) with RQ2 (trust and friction). Computed on the demo sample (all test-set frauds plus "
             "400 normal transactions), so counts are illustrative; official results are in tab 4.")
    probs = rf.predict_proba(samples[FEATURES])[:, 1]
    y = samples.Class.values
    rows = []
    for t in np.arange(0.05, 1.0, 0.05):
        pr = probs >= t
        tp = int(((pr == 1) & (y == 1)).sum()); fp = int(((pr == 1) & (y == 0)).sum()); fn = int(((pr == 0) & (y == 1)).sum())
        rows.append({"Threshold": round(t, 2), "Frauds caught (TP)": tp, "Frauds missed (FN)": fn, "Genuine challenged (FP)": fp,
                     "Precision": tp / (tp + fp) if tp + fp else np.nan, "Recall": tp / (tp + fn) if tp + fn else np.nan})
    df = pd.DataFrame(rows)
    st.line_chart(df.set_index("Threshold")[["Precision", "Recall"]])
    st.dataframe(df.style.format({"Precision": "{:.1%}", "Recall": "{:.1%}"}), width="stretch", hide_index=True)

# ================================================================== TAB 4: model comparison
with tab_cmp:
    st.subheader("Random Forest vs Isolation Forest (held-out ULB test set)")
    pretty = comp.copy()
    for c in ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]:
        pretty[c] = pretty[c].map(lambda v: "-" if pd.isna(v) else f"{v:.1%}")
    st.table(pretty.set_index("Model"))
    a, b2 = st.columns(2)
    for col, name, f in [(a, "Random Forest", "rf_cm.npy"), (b2, "Isolation Forest", "iso_cm.npy")]:
        col.markdown(f"**{name}**")
        col.dataframe(pd.DataFrame(np.load(BASE / "data" / f), index=["Actual normal", "Actual fraud"],
                                   columns=["Predicted normal", "Predicted fraud"]), width="stretch")
    st.caption("Accuracy is almost identical because only 0.17% of transactions are fraud; precision, recall and F1 are the meaningful measures.")
    st.markdown("**Which features does Random Forest rely on most?**")
    st.bar_chart(importance.head(10))
