import streamlit as st
from graph import graph

st.title("Evolution-Based Research & Action Hub - Phase 3")

st.write("Enter your research topic below and click 'Generate Report'.")

user_topic = st.text_input("Research Topic", "")

if st.button("Generate Report") and user_topic.strip():
    with st.spinner("Running workflow..."):
        state = graph.invoke({"topic": user_topic})
    st.subheader("Status")
    st.code(state.get("status", "unknown"))

    st.subheader("Research Data")
    st.code(state.get("research_data", "N/A"))

    st.subheader("Analysis")
    st.code(state.get("analysis", "N/A"))

    st.subheader("Report")
    st.code(state.get("report", "N/A"))

    if "email" in state and state["email"]:
        st.subheader("Email")
        st.code(state["email"])
else:
    st.info("Please enter a research topic and click 'Generate Report' to proceed.")