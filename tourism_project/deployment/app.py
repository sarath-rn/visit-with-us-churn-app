from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Visit With Us - Churn Predictor", layout="centered")
st.title("Visit With Us - Customer Churn Predictor")
st.write("Enter customer details below to estimate whether they will take the product (`ProdTaken`).")

# Streamlit Community Cloud runs from the repo root; fallback handles local/Colab paths
MODEL_CANDIDATES = [
    Path("tourism_project/deployment/model.joblib"),
    Path(__file__).resolve().parent / "model.joblib",
]
MODEL_PATH = next((p for p in MODEL_CANDIDATES if p.exists()), MODEL_CANDIDATES[0])


@st.cache_resource
def load_bundle(path: Path):
    return joblib.load(path)


if not MODEL_PATH.exists():
    st.error(f"Model file not found at {MODEL_PATH}. Ensure model.joblib is committed to tourism_project/deployment/.")
    st.stop()

bundle = load_bundle(MODEL_PATH)
model = bundle["model"]
encoder = bundle["encoder"]
cat_cols = bundle["cat_cols"]

# Collect user inputs into a single-row DataFrame
with st.form("churn_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=18, max_value=100, value=35)
        city_tier = st.selectbox("CityTier", [1, 2, 3])
        duration_of_pitch = st.number_input("DurationOfPitch", min_value=1, max_value=120, value=15)
        number_of_trips = st.number_input("NumberOfTrips", min_value=0, max_value=50, value=2)
        passport = st.selectbox("Passport", [0, 1])
        pitch_satisfaction = st.slider("PitchSatisfactionScore", 1, 5, 3)
        own_car = st.selectbox("OwnCar", [0, 1])
        number_of_children = st.number_input("NumberOfChildrenVisiting", min_value=0, max_value=10, value=0)
        number_of_persons = st.number_input("NumberOfPersonVisiting", min_value=1, max_value=10, value=2)

    with col2:
        monthly_income = st.number_input("MonthlyIncome", min_value=0, max_value=500000, value=22000, step=500)
        preferred_star = st.selectbox("PreferredPropertyStar", [3.0, 4.0, 5.0])
        designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
        gender = st.selectbox("Gender", ["Male", "Female"])
        marital_status = st.selectbox("MaritalStatus", ["Single", "Married", "Divorced", "Unmarried"])
        occupation = st.selectbox("Occupation", ["Salaried", "Free Lancer", "Small Business", "Large Business"])
        product_pitched = st.selectbox("ProductPitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
        type_of_contact = st.selectbox("TypeofContact", ["Company Invited", "Self Inquiry"])

    submitted = st.form_submit_button("Predict Churn / Conversion")

if submitted:
    input_df = pd.DataFrame(
        [
            {
                "Age": age,
                "TypeofContact": type_of_contact,
                "CityTier": city_tier,
                "DurationOfPitch": duration_of_pitch,
                "Occupation": occupation,
                "Gender": gender,
                "NumberOfPersonVisiting": number_of_persons,
                "NumberOfFollowups": 3,
                "ProductPitched": product_pitched,
                "PreferredPropertyStar": preferred_star,
                "MaritalStatus": marital_status,
                "NumberOfTrips": number_of_trips,
                "Passport": passport,
                "PitchSatisfactionScore": pitch_satisfaction,
                "OwnCar": own_car,
                "NumberOfChildrenVisiting": number_of_children,
                "Designation": designation,
                "MonthlyIncome": monthly_income,
            }
        ]
    )

    st.subheader("Input Summary")
    st.dataframe(input_df, use_container_width=True)

    # Encode categorical columns the same way train.py did
    active_cat_cols = [c for c in cat_cols if c in input_df.columns]
    num_cols = [c for c in input_df.columns if c not in active_cat_cols]

    if active_cat_cols:
        encoded_arr = encoder.transform(input_df[active_cat_cols])
        encoded_df = pd.DataFrame(
            encoded_arr,
            columns=encoder.get_feature_names_out(active_cat_cols),
            index=input_df.index,
        )
        X_ready = pd.concat([input_df[num_cols].reset_index(drop=True), encoded_df.reset_index(drop=True)], axis=1)
    else:
        X_ready = input_df.copy()

    # Align columns to match the trained XGBoost feature order
    booster_cols = getattr(model, "feature_names_in_", None)
    if booster_cols is not None:
        X_ready = X_ready.reindex(columns=booster_cols, fill_value=0)
    else:
        booster_names = model.get_booster().feature_names
        if booster_names:
            X_ready = X_ready.reindex(columns=booster_names, fill_value=0)

    prediction = int(model.predict(X_ready)[0])
    probability = float(model.predict_proba(X_ready)[0][1])

    st.subheader("Prediction")
    st.metric(label="Predicted ProdTaken", value=prediction)
    st.write(f"Estimated probability of `ProdTaken = 1`: **{probability:.2%}**")
