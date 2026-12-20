"""HepaPredict AI – single-page interactive educational research simulation."""
from pathlib import Path
import html
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="HepaPredict AI", page_icon="🧬", layout="wide")
LIVER_URL = "https://upload.wikimedia.org/wikipedia/commons/1/16/Human_Liver_%28NIH_BioArt_230%29.png"
VIRUS_URL = "https://thumb.wikimedia.org/wikipedia/commons/thumb/f/fa/HepatitisC.jpg/1280px-HepatitisC.jpg"

st.markdown("""
<style>
.stApp {background:#f7f5f0;color:#302a28;}
[data-testid="stHeader"] {background:rgba(247,245,240,.94);}
.block-container {max-width:1280px;padding-top:2rem;padding-bottom:2.2rem;}
.stApp h1,.stApp h2,.stApp h3,.stApp p,.stApp label {color:#302a28;}
.hero {display:flex;align-items:center;justify-content:space-between;gap:1.2rem;
  min-height:184px;border-radius:17px;padding:1.8rem 2.2rem;overflow:hidden;
  box-shadow:0 10px 28px rgba(45,36,31,.12);background-color:#302a28;margin-bottom:.8rem;}
.hero-content{max-width:760px;z-index:1}
.hero .eyebrow{font-size:.73rem;font-weight:700;letter-spacing:.12em;color:#e4caba;}
.hero h1{font-size:clamp(2.2rem,4vw,3.7rem);letter-spacing:-.045em;color:#fffaf4;margin:.45rem 0;line-height:1.08;}
.hero p{font-size:1.0rem;color:#f2e7df;margin:.65rem 0 0;max-width:610px;}
.hero-credits{margin-top:.65rem;font-size:.7rem;color:#e4caba;}
.hero-credits summary{cursor:pointer;width:fit-content;opacity:.9;}
.hero-credits div{padding-top:.4rem;line-height:1.45;color:#f2e7df;}
.hero-credits a{color:#f2e7df;}
.hero img{width:29%;max-width:265px;object-fit:contain;flex-shrink:0;filter:drop-shadow(0 8px 15px rgba(0,0,0,.25));}
[data-testid="stMetric"]{background:#fffefa;border:1px solid #e4dcd1;border-radius:13px;padding:.85rem 1.1rem;min-height:93px;}
[data-testid="stMetricValue"]{color:#713f3d;font-weight:700;}
[data-testid="stMetricLabel"]{color:#433a35;}
[data-testid="stForm"]{border:1px solid #dcd2c6;border-radius:16px;background:#fffefa;padding:1.4rem;}
[data-testid="stForm"] h3{font-size:1.01rem;color:#713f3d;margin:0 0 .2rem;}
[data-testid="stFormSubmitButton"] button{background:#793f42;border:1px solid #793f42;color:white;border-radius:8px;}
[data-testid="stFormSubmitButton"] button p{color:white;}
[data-testid="stFormSubmitButton"] button:hover{background:#5f3033;border-color:#5f3033;}
.result-box{background:#fffefa;border:1px solid #d7c5bc;border-left:5px solid #793f42;border-radius:12px;padding:1.1rem 1.3rem;margin:.35rem 0;}
.result-box small{font-size:.8rem;letter-spacing:.06em;color:#6d5750;font-weight:700;}
.result-box h2{color:#713f3d;font-size:1.72rem;margin:.35rem 0;}
@media(max-width:700px){.hero{padding:1.25rem;min-height:170px;gap:.4rem;}.hero img{width:26%;}.hero p{font-size:.88rem;}}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_bundle():
    return joblib.load(Path(__file__).resolve().parent / "hepamodel.pkl")

data = load_bundle()
model = data["model"]
cases = data["demo_cases"]
feature_order = list(model.feature_names_in_)
class_names = {
    "0=Blood Donor": "Blood Donor",
    "0s=suspect Blood Donor": "Suspect Blood Donor",
    "1=Hepatitis": "Hepatitis",
    "2=Fibrosis": "Fibrosis",
    "3=Cirrhosis": "Cirrhosis",
}

st.markdown(f"""
<div class="hero" style="background-image:linear-gradient(100deg,rgba(46,40,38,.99) 0%,rgba(64,47,46,.95) 52%,rgba(84,59,53,.68) 100%),url('{VIRUS_URL}');background-size:cover;background-position:center;">
 <div class="hero-content">
  <div class="eyebrow">BIOMEDICAL INFORMATICS · MACHINE LEARNING</div>
  <h1>HepaPredict AI</h1>
  <p>Interactive simulation of hepatitis C and liver-related research categories using routine laboratory features.</p>
  <details class="hero-credits">
    <summary>Credits</summary>
    <div>Dataset: <a href="https://doi.org/10.24432/C5D612">Lichtinghagen, Klawonn &amp; Hoffmann (2020), UCI HCV Data</a> (<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>).<br>
    Liver: <a href="https://commons.wikimedia.org/wiki/File:Human_Liver_(NIH_BioArt_230).png">NIAID / Ryan Kissinger</a>.<br>
    Virus micrograph: <a href="https://commons.wikimedia.org/wiki/File:HepatitisC.jpg">NIAID / The Rockefeller University</a> (<a href="https://creativecommons.org/licenses/by/2.0/">CC BY 2.0</a>), displayed with crop and color overlay.</div>
  </details>
 </div>
 <img src="{LIVER_URL}" alt="Illustration of the human liver">
</div>
""", unsafe_allow_html=True)

st.header("Interactive prediction")
st.caption("Adjust the preloaded research sample values and press Predict. Educational simulation only; not for medical diagnosis. Do not enter real patient data.")
selected = 0
row=cases.iloc[selected]
original = {name:row[name] for name in feature_order}

field_labels = {
    "ALB":"Albumin (ALB)",
    "ALP":"Alkaline phosphatase (ALP)",
    "ALT":"Alanine aminotransferase (ALT)",
    "AST":"Aspartate aminotransferase (AST)",
    "BIL":"Bilirubin (BIL)",
    "CHE":"Cholinesterase (CHE)",
    "CHOL":"Cholesterol (CHOL)",
    "CREA":"Creatinine (CREA)",
    "GGT":"Gamma-glutamyl transferase (GGT)",
    "CGT":"Gamma-glutamyl transferase (CGT in dataset)",
    "PROT":"Total protein (PROT)",
}
# All numeric values are in the original dataset's units; no clinical ranges are inferred.
with st.form(f"research_form_{selected}"):
    st.markdown("### Demographic information")
    dc1,dc2=st.columns(2)
    with dc1:
        age=st.slider("Age (years)",min_value=18,max_value=100,
                      value=int(original["Age"]), key=f"age_{selected}")
    with dc2:
        sex_options=["f","m"]
        sex=st.selectbox("Sex",sex_options,index=sex_options.index(str(original["Sex"])),
                         format_func=lambda x:{"f":"Female","m":"Male"}[x], key=f"sex_{selected}")
    st.markdown("### Laboratory measurements")
    st.caption("Use + / − or type values. Values are in the original dataset units; they are not medical reference ranges.")
    fields=[n for n in feature_order if n not in ("Age","Sex")]
    columns=st.columns(2)
    entered={"Age":age,"Sex":sex}
    for i,name in enumerate(fields):
        default=None if pd.isna(original[name]) else float(original[name])
        with columns[i%2]:
            value=st.number_input(field_labels.get(name,name), value=default, min_value=0.0,
                                  step=0.1, format="%.2f", key=f"{name}_{selected}")
            entered[name]=np.nan if value is None else float(value)
    submit=st.form_submit_button("Predict",type="primary",use_container_width=True)

if submit:
    example=pd.DataFrame([entered],columns=feature_order)
    prediction=str(model.predict(example)[0])
    clean=class_names.get(prediction, prediction)
    same=all(
        str(entered[n])==str(original[n]) if n=="Sex" else
        bool(np.isclose(float(entered[n]), float(original[n]), equal_nan=True))
        for n in feature_order
    )
    st.markdown(f'<div class="result-box"><small>MODEL OUTPUT · SIMULATION</small><h2>{html.escape(clean)}</h2><p>Decision Tree classification of the entered simulated feature values.</p></div>',unsafe_allow_html=True)
    if same:
        actual=str(row["Category"])
        st.write("**Recorded dataset label:** "+class_names.get(actual,actual))
        if prediction==actual:
            st.info("The prediction matches the recorded research label.")
        else:
            st.warning("The prediction differs from the recorded research label.")
    else:
        st.caption("The values have been modified. No verified ground-truth label exists for this simulated combination.")
    st.caption("This predicted category is an educational model output, not a medical finding.")
