
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="HepaPredict AI",
    page_icon="🧬",
    layout="wide"
)

data = joblib.load("hepamodel.pkl")
model = data["model"]

st.sidebar.title("🧬 HepaPredict AI")
st.sidebar.write("AI & Machine Learning Project")
st.sidebar.write("Microbiology | Bioinformatics")
st.sidebar.divider()

st.title("🧬 HepaPredict AI")
st.subheader("Machine Learning-Based Hepatitis C Classification")

st.warning(
    "Educational research prototype only. "
    "Not for medical diagnosis or treatment decisions."
)

c1, c2, c3 = st.columns(3)

c1.metric("Dataset Records", 615)
c2.metric("Test Accuracy", f"{data['test_accuracy']:.2%}")
c3.metric("Macro F1 Score", f"{data['test_f1']:.2%}")

tab1, tab2, tab3 = st.tabs([
    "Model Comparison",
    "Prediction Demo",
    "Model Evaluation"
])

with tab1:

    st.header("Machine Learning Models")

    results = data["results"]

    st.dataframe(
        results.round(2),
        hide_index=True
    )

    st.bar_chart(results.set_index("Model"))

    st.info("Selected Model: " + data["model_name"])

with tab2:

    st.header("Laboratory Data Classification")

    st.write(
        "Select an example from the held-out "
        "research dataset."
    )

    cases = data["demo_cases"]

    selected = st.selectbox(
        "Select example case",
        options=list(range(len(cases))),
        format_func=lambda x: f"Case {x+1}"
    )

    row = cases.iloc[[selected]]
    features = row.drop(columns=["Category"])

    st.subheader("Laboratory Parameters")
    st.dataframe(features, hide_index=True)

    if st.button("Run Prediction", type="primary"):

        prediction = model.predict(features)[0]
        actual = row["Category"].iloc[0]

        st.subheader("Model Prediction")
        st.write(prediction)

        st.write("Recorded dataset category:", actual)

        if prediction == actual:
            st.success("Prediction matches the dataset label.")
        else:
            st.warning("Prediction does not match the dataset label.")

        st.caption(
            "This prediction is a dataset demonstration, "
            "not a medical diagnosis."
        )

with tab3:

    st.header("Confusion Matrix")

    matrix = pd.DataFrame(
        data["confusion_matrix"],
        index=data["classes"],
        columns=data["classes"]
    )

    st.dataframe(matrix)

    st.warning(
        "The dataset is imbalanced and minority-class "
        "performance is limited. Clinical validation "
        "has not been performed."
    )

st.divider()

st.caption(
    "Dataset: UCI Machine Learning Repository — "
    "HCV Data (2020), 615 records."
)

st.markdown(
    "[Original Dataset](https://archive.ics.uci.edu/dataset/571/hcv+data)"
)
