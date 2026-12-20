"""HepaPredict AI: educational HCV dataset demonstration."""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="HepaPredict AI", page_icon="🧬", layout="wide")

LIVER_URL = "https://upload.wikimedia.org/wikipedia/commons/1/16/Human_Liver_%28NIH_BioArt_230%29.png"
VIRUS_URL = "https://thumb.wikimedia.org/wikipedia/commons/thumb/f/fa/HepatitisC.jpg/1280px-HepatitisC.jpg"

st.markdown("""
<style>
.stApp {background: #f7f5f0; color:#302a28;}
[data-testid="stHeader"] {background: rgba(247,245,240,.95);}
.block-container {max-width: 1280px; padding-top: 2.2rem; padding-bottom:3rem;}
[data-testid="stSidebar"] {background:#eae4db; border-right:1px solid #dcd4cb;}
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] p,[data-testid="stSidebar"] label {color:#302a28;}
.stApp h1, .stApp h2, .stApp h3, .stApp p,
.stApp label, .stApp [data-testid="stCaptionContainer"] {color:#302a28;}
.hero {
  background-color:#302a28;
  border-radius:18px; overflow:hidden;
  display:flex; align-items:center; justify-content:space-between;
  gap:1.25rem; padding:2.3rem 2.5rem; min-height:245px;
  margin:0 0 1.1rem; color:#fffaf4;
  box-shadow:0 10px 28px rgba(45,36,31,.12);
}
.hero-content {max-width:720px; position:relative; z-index:1;}
.hero .eyebrow {font-size:.75rem; letter-spacing:.17em; color:#e4caba; font-weight:700;}
.hero h1 {font-size:clamp(2.3rem,4vw,4.2rem); color:#fffaf4;
  line-height:1.06; letter-spacing:-.04em; margin:.65rem 0;}
.hero p {font-size:1.05rem; color:#f2e7df; max-width:600px; margin:.75rem 0 0;}
.hero img {width:34%; max-width:340px; object-fit:contain; flex-shrink:0; filter:drop-shadow(0 10px 22px rgba(0,0,0,.3));}
[data-testid="stMetric"] {background:#fffefa; border:1px solid #e4dcd1;
  border-radius:14px; padding:1.1rem 1.2rem; min-height:108px;
  box-shadow:0 3px 14px rgba(50,45,36,.035);}
[data-testid="stMetricValue"] {color:#713f3d; font-weight:700;}
[data-testid="stMetricLabel"] {color:#433a35;}
[data-testid="stTabs"] {margin-top:.8rem;}
[data-testid="stTabs"] button {color:#554843; font-weight:600;}
[data-testid="stTabs"] button[aria-selected="true"] {color:#793f42;}
.stButton button[kind="primary"] {background:#793f42; color:#fff; border:1px solid #793f42; border-radius:8px;}
.stButton button[kind="primary"]:hover {background:#5f3033; border-color:#5f3033; color:#fff;}
.stButton button[kind="primary"] p {color:#fff;}
.context-card {border:1px solid #e1d9cd; background:#fffefa; border-radius:14px; padding:1.2rem 1.35rem; margin:.6rem 0;}
.context-card h3 {margin:0 0 .4rem; color:#713f3d; font-size:1.1rem;}
.context-card p {margin:0; font-size:.97rem; line-height:1.55;}
@media(max-width:700px){.hero{padding:1.5rem; min-height:200px;gap:.4rem;}
.hero img{width:29%;}.hero p{font-size:.92rem;}}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_bundle():
    return joblib.load(Path(__file__).resolve().parent / "hepamodel.pkl")

data = load_bundle()
model = data["model"]
classes = data["classes"]

st.markdown(
    f"""
<div class="hero"
 style="background-image:linear-gradient(100deg,rgba(46,40,38,.99) 0%,rgba(64,47,46,.96) 49%,rgba(84,59,53,.68) 100%),url('{VIRUS_URL}');background-size:cover;background-position:center;">
  <div class="hero-content">
    <div class="eyebrow">BIOMEDICAL INFORMATICS · AI &amp; MACHINE LEARNING</div>
    <h1>HepaPredict AI</h1>
    <p>Exploring the classification of hepatitis C and liver-related categories using laboratory measurements and supervised machine learning.</p>
  </div>
  <img src="{LIVER_URL}" alt="Illustration of the human liver">
</div>
""", unsafe_allow_html=True
)

st.sidebar.title("HepaPredict AI")
st.sidebar.caption("Biomedical informatics course project")
st.sidebar.markdown("**Research dataset**")
st.sidebar.write("UCI HCV Data · 615 records")
st.sidebar.markdown("**Selected model**")
st.sidebar.write(data["model_name"])
st.sidebar.divider()
st.sidebar.write("Designed for classroom demonstration, not clinical diagnosis.")
st.sidebar.markdown("[Read about hepatitis C (WHO)](https://www.who.int/news-room/fact-sheets/detail/hepatitis-c)")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Dataset records", "615")
m2.metric("Input features", "12")
m3.metric("Test accuracy", f"{data['test_accuracy']:.2%}")
m4.metric("Test macro F1", f"{data['test_f1']:.2%}")

st.info("Educational research prototype. The model is not clinically validated and must not be used for patient diagnosis, screening or treatment decisions.")

overview, comparison, demo, evaluation = st.tabs(
    ["Disease overview", "Model comparison", "Prediction demo", "Evaluation"]
)

with overview:
    about, picture = st.columns([1.45, 1], gap="large")
    with about:
        st.header("Understanding hepatitis C")
        st.write("Hepatitis C is caused by the hepatitis C virus (HCV), which is transmitted mainly through exposure to infected blood. It can cause liver inflammation and may become a chronic infection.")
        st.markdown("""
<div class="context-card"><h3>Hepatitis</h3><p>Inflammation of the liver. HCV can cause acute or chronic infection.</p></div>
<div class="context-card"><h3>Fibrosis</h3><p>Scarring that can develop following repeated or persistent liver injury.</p></div>
<div class="context-card"><h3>Cirrhosis</h3><p>Advanced liver scarring, which may impair the organ's function.</p></div>
""", unsafe_allow_html=True)
        st.caption("Medical background: World Health Organization, Hepatitis C fact sheet.")
        st.markdown("[WHO information on HCV](https://www.who.int/news-room/fact-sheets/detail/hepatitis-c)")
    with picture:
        st.image(VIRUS_URL, caption="Colorized electron micrograph of hepatitis C virus. NIAID and The Rockefeller University.", use_container_width=True)
        st.caption("Routine laboratory results cannot confirm HCV infection. Clinical testing uses appropriate antibody and HCV RNA testing.")
    st.divider()
    st.subheader("Project objective")
    st.write("Compare supervised learning algorithms on a public research dataset and demonstrate how demographic and biochemical variables can be used for classification. The five dataset labels are blood donor, suspect blood donor, hepatitis, fibrosis and cirrhosis.")
    st.subheader("Research workflow")
    st.markdown("**Dataset → Stratified train/test split → Missing-value handling and encoding → Model training → Cross-validation → Held-out test → Streamlit demonstration**")
    st.caption("UCI dataset: 615 observations, 12 features, 492 training and 123 testing records. Preprocessing is fitted within the training pipeline.")

with comparison:
    st.header("Model comparison")
    st.caption("Five-fold cross-validation on the training split. Higher macro F1 gives more equal importance to each of the five categories.")
    results = data["results"].copy()
    st.bar_chart(results.set_index("Model")[["Accuracy (%)", "Macro F1 (%)"]], color=["#8B4C4B", "#B5A18E"], stack=False)
    st.dataframe(results.round(2), hide_index=True, use_container_width=True)
    st.write("**Selected by mean cross-validation macro F1:** " + data["model_name"])
    st.caption("Accuracy alone can be misleading when one category contains most of the records.")

with demo:
    st.header("Research prediction demonstration")
    st.write("Choose an example from the held-out public research dataset to view its laboratory features and compare the model's label against the recorded category.")
    cases = data["demo_cases"]
    selected = st.selectbox(
        "Example case", list(range(len(cases))),
        format_func=lambda i: f"Research case {i+1:02d}"
    )
    row = cases.iloc[[selected]]
    features = row.drop(columns=["Category"])
    st.dataframe(features, hide_index=True, use_container_width=True)
    if st.button("Run example prediction", type="primary"):
        prediction = model.predict(features)[0]
        actual = row["Category"].iloc[0]
        left, right = st.columns(2)
        left.markdown("**Model output**")
        left.subheader(str(prediction))
        right.markdown("**Recorded research label**")
        right.subheader(str(actual))
        if prediction == actual:
            st.info("The model output matches this research label.")
        else:
            st.warning("The model output differs from this research label.")
        st.caption("This demonstration does not establish a medical diagnosis or clinical risk.")
    with st.expander("About the input variables"):
        st.write("Age, sex, albumin (ALB), alkaline phosphatase (ALP), alanine aminotransferase (ALT), aspartate aminotransferase (AST), bilirubin (BIL), cholinesterase (CHE), cholesterol (CHOL), creatinine (CREA), gamma-glutamyl transferase (GGT), and total protein (PROT).")
        st.caption("Use dataset examples only; no personal medical records are needed.")

with evaluation:
    st.header("Independent test-set evaluation")
    st.caption("The following results use the 123 observations held out from training and model selection.")
    matrix = pd.DataFrame(data["confusion_matrix"], index=classes, columns=classes)
    st.dataframe(matrix, use_container_width=True)
    st.caption("Confusion matrix: rows are recorded labels; columns are model outputs.")
    totals = matrix.sum(axis=1)
    recall = pd.DataFrame({
        "Category": classes,
        "Test support": totals.tolist(),
        "Recall (%)": [round(100 * matrix.iloc[i, i] / totals.iloc[i], 2) if totals.iloc[i] else 0.0 for i in range(len(classes))]
    })
    st.subheader("Category-level performance")
    st.bar_chart(recall.set_index("Category")["Recall (%)"], color="#8B4C4B")
    st.dataframe(recall, hide_index=True, use_container_width=True)
    st.warning("Important limitation: 533 of the 615 records are blood donors; some categories have very few observations. A high overall accuracy does not demonstrate reliable recognition of hepatitis, fibrosis or cirrhosis.")
    st.write("Further development would need representative data, external validation, and clinical assessment.")

st.divider()
with st.expander("Dataset, medical sources and image credits"):
    st.markdown("**Dataset:** Lichtinghagen, R., Klawonn, F., & Hoffmann, G. (2020). HCV data [Dataset]. UCI Machine Learning Repository. [DOI: 10.24432/C5D612](https://doi.org/10.24432/C5D612). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The records were split into training and test subsets; a small subset is displayed for demonstration.")
    st.markdown("**Medical information:** [WHO – Hepatitis C](https://www.who.int/news-room/fact-sheets/detail/hepatitis-c).")
    st.markdown("**Liver artwork:** [Human Liver, NIH BioArt 230](https://commons.wikimedia.org/wiki/File:Human_Liver_(NIH_BioArt_230).png), courtesy of NIAID / Ryan Kissinger (public domain in the US).")
    st.markdown("**HCV micrograph:** [HepatitisC.jpg](https://commons.wikimedia.org/wiki/File:HepatitisC.jpg), Maria Teresa Catanese and Charles M. Rice, The Rockefeller University; colorized by NIAID, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). The banner uses a cropped display with a color overlay.")
st.caption("HepaPredict AI · Biomedical informatics course project · Educational demonstration only")
