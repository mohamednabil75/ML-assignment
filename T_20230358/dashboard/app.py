"""CairoGo dashboard starter (V4, Streamlit).  Run from the team folder:   streamlit run dashboard/app.py
Reads the team's own files (results.json, holdout_predictions.csv, decisions.csv, segments.csv, dashboard/summary.json).
Replace every TODO with your team's real content. Allowed alternatives: Gradio (dashboard/app.py) or static HTML (dashboard/index.html).
Graded (0.30): the app starts (0.10), dashboard/summary.json matches decisions.csv (0.05), screenshot checklist (0.15)."""
import json, os
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rd = lambda f: os.path.join(ROOT, f)
res = json.load(open(rd("results.json"))) if os.path.exists(rd("results.json")) else {}
dec = pd.read_csv(rd("decisions.csv")) if os.path.exists(rd("decisions.csv")) else pd.DataFrame(columns=["trip_id", "action", "p_fail", "est_benefit"])
summ = json.load(open(rd("dashboard/summary.json"))) if os.path.exists(rd("dashboard/summary.json")) else {}

st.set_page_config(page_title="CairoGo Operations", layout="wide")
st.title("CairoGo Operations - risk and recommended actions")
st.warning("All money figures are ESTIMATES under the published decision assumptions (simulated, not observed profit).")

a, b, c, d = st.columns(4)
a.metric("Requests", summ.get("n_requests", len(dec)))
b.metric("Actions used / capacity", f"{summ.get('n_actions', 0)} / {summ.get('capacity', '?')}")
c.metric("Budget used (EGP)", f"{summ.get('total_cost', 0):,.0f} / {summ.get('budget', 0):,.0f}")
d.metric("Estimated benefit (EGP)", f"{summ.get('est_benefit_total', 0):,.0f}")

st.header("1. Failure-risk summary and model comparison")
v = res.get("validation", {})
rows = [{"model": k,"AUC": m.get("auc"),"recall@15%": m.get("recall_at_15"),"Brier": m.get("brier"),"cost": m.get("cost"),} 
        for k, m in v.items() if isinstance(m, dict) and "auc" in m]
if rows:
    model_table = pd.DataFrame(rows).set_index("model")
    st.dataframe(model_table.round(3))
    st.caption("Models are compared on the fair time-based holdout validation. HGB has the highest AUC and recall@15%.")
else:
    st.info("No validation model metrics were available.")

st.header("2. Requests to act on first")
st.dataframe(dec[dec.action != "NO_ACTION"].sort_values("est_benefit", ascending=False).head(15))

st.header("3. Recommended actions and budget")
action_counts = dec["action"].value_counts().sort_values(ascending=False)
st.bar_chart(action_counts)
st.caption(f"{int(dec.action.ne('NO_ACTION').sum())} requests receive an action; {int((dec.action == 'NO_ACTION').sum())} receive no action.")
eb = (res.get("decision", {}).get("public_holdout", {}) or {}).get("est_benefit", {})
if eb:
    baseline_table = pd.DataFrame([
        {"policy": k.replace("_", " ").title(), "estimated benefit (EGP)": v}
        for k, v in eb.items()
    ]).set_index("policy")
    st.dataframe(baseline_table.round(2))
else:
    st.info("No public-holdout baseline comparison is available.")

st.header("4. Customer segments")
segmentation = res.get("segmentation", {})
interpreting = res.get("segment_interpretations", {})
segment_analysis = (res.get("decision", {}).get("segments_analysis", {}) or {})
segment_table = segment_analysis.get("segment_table", [])
if segment_table:
    segment_df = pd.DataFrame(segment_table).set_index("cluster")
    st.dataframe(segment_df.round(3))

if interpreting:
    for cluster in sorted(interpreting, key=lambda x: int(x)):
        st.markdown(f"**Cluster {cluster}:** {interpreting[cluster]}")

if segment_analysis:
    difference = segment_analysis.get("difference")
    if difference is not None:
        st.warning(
            f"Segments hurt this policy in the simulated recent-labelled check: "
            f"{segment_analysis.get('policy_with_segments_sim', 0):,.0f} EGP with segments versus "
            f"{segment_analysis.get('policy_without_segments_sim', 0):,.0f} EGP without segments "
            f"(difference {difference:,.0f} EGP)."
        )

if segmentation:
    st.caption(
        f"{segmentation.get('method', 'kmeans').upper()} k={segmentation.get('k', '?')}; "
        f"silhouette={segmentation.get('silhouette', 0):.3f}; "
        f"stability ARI={segmentation.get('stability_ari', 0):.3f}."
    )

st.header("5. Recommendation")
segment_difference = res.get("decision", {}).get("segments_analysis", {}).get("difference", 0)
top_action_message = (
    f"The V4 policy estimates {summ.get('est_benefit_total', 0):,.0f} EGP benefit using "
    f"{summ.get('total_cost', 0):,.0f} EGP of the {summ.get('budget', 0):,.0f} EGP budget. "
    f"Segments reduce the simulated benefit by {abs(segment_difference):,.0f} EGP "
    f"(difference {segment_difference:,.0f} EGP). These are simulated estimates."
)
st.success(top_action_message)
