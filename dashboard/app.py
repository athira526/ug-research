from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]

st.set_page_config(page_title="UG Research Dashboard", layout="wide")
st.title("UG Research Waste Management Dashboard")

results_dir = PROJECT_ROOT / "results"
runtime_dir = PROJECT_ROOT / "runtime"

st.sidebar.header("Project Paths")
st.sidebar.write(f"Project root: `{PROJECT_ROOT}`")
st.sidebar.write(f"Results dir: `{results_dir}`")
st.sidebar.write(f"Runtime dir: `{runtime_dir}`")

report_csv = results_dir / "reports" / "comparative_results.csv"
metadata_csvs = sorted((runtime_dir / "metadata").glob("*.csv")) if (runtime_dir / "metadata").exists() else []
routed_csv = runtime_dir / "queues" / "routed_metadata.csv"
route_summary_json = runtime_dir / "routes" / "route_summary.json"
ledger_jsonl = runtime_dir / "ledger" / "local_ledger.jsonl"

tab1, tab2, tab3, tab4 = st.tabs(["Experiments", "Metadata", "Routing", "Ledger"])

with tab1:
    st.subheader("Comparative Training Results")
    if report_csv.exists():
        st.dataframe(pd.read_csv(report_csv), use_container_width=True)
    else:
        st.info("No experiment report found yet. Run the comparative experiments first.")

with tab2:
    st.subheader("Waste Metadata")
    if metadata_csvs:
        latest_metadata = metadata_csvs[-1]
        st.caption(f"Latest metadata file: {latest_metadata.name}")
        st.dataframe(pd.read_csv(latest_metadata).head(200), use_container_width=True)
    else:
        st.info("No metadata files found yet.")

with tab3:
    st.subheader("Confidence Routing And Route Planning")
    col1, col2 = st.columns(2)
    with col1:
        if routed_csv.exists():
            routed_df = pd.read_csv(routed_csv)
            st.metric("Routed detections", len(routed_df))
            st.dataframe(
                routed_df[["detection_id", "predicted_label", "confidence", "routing_decision"]].head(200),
                use_container_width=True,
            )
        else:
            st.info("No routed metadata file found yet.")
    with col2:
        if route_summary_json.exists():
            st.json(Path(route_summary_json).read_text(encoding="utf-8"))
        else:
            st.info("No route summary found yet.")

with tab4:
    st.subheader("Ledger Events")
    if ledger_jsonl.exists():
        ledger_rows = [pd.read_json(ledger_jsonl, lines=True)]
        ledger_df = pd.concat(ledger_rows, ignore_index=True)
        st.metric("Ledger events", len(ledger_df))
        st.dataframe(ledger_df.head(200), use_container_width=True)
    else:
        st.info("No ledger events found yet.")
