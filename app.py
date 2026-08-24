import streamlit as st
import pandas as pd


st.set_page_config(page_title="Colab Streamlit App", layout="wide")

st.title("Colab Streamlit App")
st.caption("Replace this starter code with the cleaned logic from your notebook.")

uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

if uploaded_file is None:
    st.info("Upload a CSV file to preview it here.")
else:
    df = pd.read_csv(uploaded_file)

    st.subheader("Data Preview")
    st.dataframe(df.head(50), use_container_width=True)

    st.subheader("Summary")
    st.write(df.describe(include="all"))
