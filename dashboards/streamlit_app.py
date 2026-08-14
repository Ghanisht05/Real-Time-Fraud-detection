"""Analyst review queue.

Deliberately plain: this is the operational surface for a fraud analyst, not
the point of the project.  It answers three questions --
    what is in my queue, why was it flagged, and is the model still healthy.

    streamlit run dashboards/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from core.config import ARTIFACT_DIR, REPORT_DIR  # noqa: E402
from data.duckdb_io import DECISION_LOG, data_path  # noqa: E402
from policy.reason_codes import all_codes  # noqa: E402

st.set_page_config(page_title="Fraud analyst queue", page_icon=":lock:", layout="wide")

DECISION_COLOURS = {"APPROVE": "#2e7d32", "REVIEW": "#f9a825", "DECLINE": "#c62828"}


@st.cache_data(ttl=15)
def load_decisions() -> pd.DataFrame:
    path = Path(data_path(DECISION_LOG))
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_parquet(path)
    frame["event_ts"] = pd.to_datetime(frame["event_ts"], utc=True)
    return frame.sort_values("event_ts", ascending=False)


@st.cache_data(ttl=30)
def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


decisions = load_decisions()

st.title("Fraud decisioning — analyst console")

if decisions.empty:
    st.warning(
        "No decision log yet. Run `make demo` (or `python -m simulator.producer` "
        "then `python -m serving.consumer`) to populate it."
    )
    st.stop()

# ----------------------------------------------------------------- headline
total = len(decisions)
counts = decisions["decision"].value_counts()
review = int(counts.get("REVIEW", 0))
decline = int(counts.get("DECLINE", 0))
caught_value = float(
    decisions.loc[(decisions["decision"] != "APPROVE") & (decisions["is_fraud"] == 1), "amount"].sum()
)
fraud_value = float(decisions.loc[decisions["is_fraud"] == 1, "amount"].sum())

columns = st.columns(6)
columns[0].metric("Transactions scored", f"{total:,}")
columns[1].metric("Review queue", f"{review:,}", f"{review / total:.2%} of volume")
columns[2].metric("Declined", f"{decline:,}", f"{decline / total:.2%} of volume")
columns[3].metric("Value detection rate", f"{(caught_value / fraud_value if fraud_value else 0):.1%}")
columns[4].metric("p99 latency", f"{decisions['latency_ms'].quantile(0.99):.1f} ms")
columns[5].metric("Median latency", f"{decisions['latency_ms'].median():.2f} ms")

tab_queue, tab_health, tab_codes = st.tabs(["Review queue", "Model health", "Reason codes"])

# ------------------------------------------------------------------- queue
with tab_queue:
    left, right = st.columns([1, 3])
    with left:
        outcome = st.multiselect("Decision", ["DECLINE", "REVIEW", "APPROVE"], default=["DECLINE", "REVIEW"])
        min_amount = st.number_input("Minimum amount", value=0.0, step=500.0)
        only_rules = st.checkbox("Only rule-driven decisions", value=False)
        sort_by = st.selectbox("Sort by", ["amount", "risk_score", "event_ts"], index=0)

    queue = decisions[decisions["decision"].isin(outcome) & (decisions["amount"] >= min_amount)]
    if only_rules:
        queue = queue[queue["decided_by"].str.startswith("rule")]
    queue = queue.sort_values(sort_by, ascending=False)

    with right:
        st.caption(
            f"{len(queue):,} items · sorted by {sort_by} · "
            "work the top of the queue first: value at risk, not count"
        )
        st.dataframe(
            queue[
                [
                    "event_ts", "txn_id", "card_id", "merchant_id", "mcc", "amount",
                    "decision", "risk_score", "amount_band", "decided_by",
                    "rule_hits", "reason_codes", "reason_text", "latency_ms",
                ]
            ].head(400),
            use_container_width=True,
            hide_index=True,
            column_config={
                "amount": st.column_config.NumberColumn(format="%.2f"),
                "risk_score": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.3f"),
            },
        )

    st.subheader("Case detail")
    if len(queue):
        case_id = st.selectbox("Transaction", queue["txn_id"].head(200).tolist())
        case = queue[queue["txn_id"] == case_id].iloc[0]
        detail_left, detail_right = st.columns(2)
        with detail_left:
            st.markdown(
                f"**{case['decision']}** · score `{case['risk_score']:.4f}` "
                f"· band `{case['amount_band']}` · decided by `{case['decided_by']}`"
            )
            st.markdown(f"Amount **{case['amount']:,.2f}** at `{case['merchant_id']}` (MCC {case['mcc']})")
            st.markdown(f"Card `{case['card_id']}` · {case['event_ts']}")
        with detail_right:
            st.markdown("**Adverse action reasons**")
            for code, text in zip(
                str(case["reason_codes"]).split(","), str(case["reason_text"]).split(" | "), strict=False
            ):
                if code:
                    st.markdown(f"- `{code}` {text}")
            if case["rule_hits"]:
                st.markdown("**Rules fired**: " + ", ".join(f"`{r}`" for r in str(case["rule_hits"]).split(",")))

# ------------------------------------------------------------------ health
with tab_health:
    health_left, health_right = st.columns(2)
    with health_left:
        st.plotly_chart(
            px.histogram(
                decisions, x="risk_score", color="decision", nbins=50,
                color_discrete_map=DECISION_COLOURS, title="Score distribution by decision",
            ),
            use_container_width=True,
        )
    with health_right:
        st.plotly_chart(
            px.histogram(decisions, x="latency_ms", nbins=60, title="Decision latency (ms)"),
            use_container_width=True,
        )

    if decisions["shadow_risk_score"].notna().any():
        st.subheader("Champion vs challenger (shadow mode)")
        shadow = decisions.dropna(subset=["shadow_risk_score"])
        st.plotly_chart(
            px.scatter(
                shadow.sample(min(4000, len(shadow))),
                x="risk_score", y="shadow_risk_score", color="decision",
                color_discrete_map=DECISION_COLOURS, opacity=0.5,
                labels={"risk_score": "champion", "shadow_risk_score": "challenger"},
                title="The challenger scores every transaction but decides none",
            ),
            use_container_width=True,
        )

    drift = load_json(REPORT_DIR / "drift_report.json")
    if drift:
        st.subheader("Drift monitor")
        st.write(
            f"Injected at `{drift.get('drift_injected_at')}` · "
            f"detected at `{drift.get('detected_at')}` · "
            f"**{drift.get('minutes_to_detect')} minutes** of stream time"
        )
        psi_frame = pd.DataFrame(drift.get("psi_before_vs_after", []))
        if not psi_frame.empty:
            st.plotly_chart(
                px.bar(psi_frame.head(12), x="psi", y="feature", orientation="h", color="status",
                       title="PSI, pre-drift vs post-drift"),
                use_container_width=True,
            )

    training = load_json(REPORT_DIR / "training_report.json")
    if training:
        st.subheader("Model report (test window)")
        st.dataframe(
            pd.DataFrame({name: payload["test"] for name, payload in training["models"].items()}).T,
            use_container_width=True,
        )

# ------------------------------------------------------------------- codes
with tab_codes:
    st.markdown(
        "Every non-approve decision returns up to three of these, derived from "
        "the SHAP contributions of the champion model."
    )
    st.dataframe(
        pd.DataFrame(sorted(all_codes().items()), columns=["code", "description"]),
        use_container_width=True, hide_index=True,
    )
    thresholds = load_json(ARTIFACT_DIR / "thresholds.json")
    if thresholds:
        st.subheader("Operating point")
        st.dataframe(pd.DataFrame(thresholds["bands"]).T, use_container_width=True)
