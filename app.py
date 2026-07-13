import streamlit as st
import pandas as pd

from utils import predict

#Configuration
st.set_page_config(

    page_title="Xylazine Dosage Detection",

    page_icon="🐶",

    layout="wide"
)

#Title
st.title("🐶 Xylazine Dosage Detection")

st.write(
    """
Predict whether a xylazine dosage is **Safe** or **Unsafe**
using the trained XGBoost model.
"""
)

#Sidebar
st.sidebar.header("Dog Information")

#input fields
weight = st.sidebar.number_input(
    "Weight (kg)",
    1.0,
    80.0,
    20.0
)

age = st.sidebar.number_input(
    "Age (Years)",
    0.1,
    20.0,
    5.0
)

bcs = st.sidebar.slider(
    "Body Condition Score",
    1,
    9,
    5
)

rbc = st.sidebar.number_input(
    "RBC",
    value=6.5
)

hb = st.sidebar.number_input(
    "Hemoglobin",
    value=13.0
)

wbc = st.sidebar.number_input(
    "WBC",
    value=9.0
)

platelets = st.sidebar.number_input(
    "Platelets",
    value=300.0
)

glucose = st.sidebar.number_input(
    "Glucose",
    value=90.0
)

creatinine = st.sidebar.number_input(
    "Creatinine",
    value=1.0
)

alt = st.sidebar.number_input(
    "ALT",
    value=45.0
)

vd = st.sidebar.number_input(
    "Volume of Distribution",
    value=1.5
)

ke = st.sidebar.number_input(
    "Elimination Rate",
    value=0.2
)

cl = st.sidebar.number_input(
    "Clearance",
    value=0.3
)

half_life = st.sidebar.number_input(
    "Half Life",
    value=2.5
)

fi = st.sidebar.number_input(
    "Bioavailability",
    value=0.8
)

effective_dose = st.sidebar.number_input(
    "Effective Dose",
    value=1.2
)

xylazine_dose = st.sidebar.number_input(
    "Xylazine Dose",
    value=1.0
)

auc = st.sidebar.number_input(
    "AUC",
    value=150.0
)

cmax = st.sidebar.number_input(
    "Cmax",
    value=8.0
)

#categorical features
breed = st.sidebar.selectbox(
    "Breed",
    [
        "Labrador",
        "German Shepherd",
        "Golden Retriever",
        "Beagle",
        "Poodle"
    ]
)

age_group = st.sidebar.selectbox(
    "Age Group",
    [
        "Young",
        "Adult",
        "Senior"
    ]
)

genotype = st.sidebar.selectbox(
    "CYP2B11 Genotype",
    [
        "Normal",
        "Intermediate",
        "Poor"
    ]
)

#predict button
if st.button("Predict"):
#create a dataframe with the input values
input_df = pd.DataFrame({

    "Weight_kg":[weight],
    "Age_years":[age],
    "BCS":[bcs],
    "RBC":[rbc],
    "Hb":[hb],
    "WBC":[wbc],
    "Platelets":[platelets],
    "Glucose":[glucose],
    "Creatinine":[creatinine],
    "ALT":[alt],
    "Vd":[vd],
    "ke":[ke],
    "CL":[cl],
    "Half_Life_hr":[half_life],
    "fi":[fi],
    "Effective_Dose":[effective_dose],
    "Xylazine_Dose":[xylazine_dose],
    "AUC":[auc],
    "Cmax":[cmax],

    "Breed":[breed],
    "Age_Group":[age_group],
    "CYP2B11_Genotype":[genotype]

})

prediction, probability = predict(input_df)

#Display the prediction and probability
st.divider()

st.subheader("Prediction")
if prediction == 1:

    st.success("✅ SAFE DOSAGE")

else:

    st.error("❌ UNSAFE DOSAGE")

#Probablity
st.metric(
    "Confidence",
    f"{probability*100:.2f}%"
)

#Footer
st.markdown("---")

st.write(
    "Developed using XGBoost + ML-PK Framework"
)