import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="LLM Observability", layout="wide")

st.title("LLM Inference Observability Dashboard")

df = pd.read_csv("results.csv")

st.sidebar.header("Filters")

models = st.sidebar.multiselect(
    "Models",
    df["model"].unique(),
    default=list(df["model"].unique())
)

metric = st.sidebar.selectbox(
    "Metric",
    ["ttft_sec", "latency_sec", "tokens_per_sec"]
)

filtered = df[df["model"].isin(models)]

col1, col2 = st.columns(2)

with col1:
    st.subheader(f"{metric} by model")
    fig = px.box(filtered, x="model", y=metric, color="model")
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Latency vs Prompt Length")
    fig2 = px.scatter(
        filtered,
        x="prompt_length",
        y="latency_sec",
        color="model"
    )
    st.plotly_chart(fig2, use_container_width=True)

st.subheader("Raw data")
st.dataframe(filtered)