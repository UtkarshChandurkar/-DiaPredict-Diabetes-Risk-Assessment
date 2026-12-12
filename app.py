
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import shap

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="DiaPredict",
    page_icon="🩺",
    layout="wide"
)

FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age"
]

LABELS = {
    "Pregnancies": "Pregnancies",
    "Glucose": "Glucose",
    "BloodPressure": "Blood Pressure",
    "SkinThickness": "Skin Thickness",
    "Insulin": "Insulin",
    "BMI": "BMI",
    "DiabetesPedigreeFunction": "Diabetes Pedigree Function",
    "Age": "Age"
}

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    bundle = joblib.load("final_diabetes_model.joblib")

    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError(
            "Model bundle must contain a 'model' key."
        )

    model = bundle["model"]
    features = bundle.get("features", FEATURES)

    if list(features) != FEATURES:
        raise ValueError(
            "Model feature order does not match the application."
        )

    return bundle, model


try:
    bundle, model = load_model()

except Exception as e:
    st.error("Model loading failed.")
    st.exception(e)
    st.stop()


# --------------------------------------------------
# SHAP MODEL SETUP
# --------------------------------------------------

if hasattr(model, "steps") and hasattr(model, "named_steps"):
    estimator = model.steps[-1][1]
    transformer = model[:-1]
else:
    estimator = model
    transformer = bundle.get("preprocessor")


def get_transformed_data(patient):

    if hasattr(model, "steps") and hasattr(model, "named_steps"):
        return transformer.transform(patient)

    if transformer is not None:
        return transformer.transform(patient)

    return patient.to_numpy()


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "patient" not in st.session_state:
    st.session_state["patient"] = None

if "prediction" not in st.session_state:
    st.session_state["prediction"] = None

if "probability" not in st.session_state:
    st.session_state["probability"] = None


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("🩺 DiaPredict")
    st.caption("INTELLIGENT HEALTH ASSESSMENT")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Home",
            "Health Assessment",
            "Prediction Explanation"
        ],
        key="main_navigation"
    )

    st.divider()

    st.caption("Machine Learning | Explainable AI")


# --------------------------------------------------
# HOME
# --------------------------------------------------

if page == "Home":

    st.title("🩺 DiaPredict")

    st.subheader("Intelligent Health Assessment")

    st.header("Understand your health better.")

    st.write(
        "Generate a diabetes prediction using patient "
        "health measurements and understand which factors "
        "influenced the model's result."
    )

    st.divider()

    st.subheader("Welcome")

    st.write(
        "Start by entering patient measurements. "
        "After prediction, explore the individual "
        "SHAP explanation."
    )

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.subheader("🧑‍⚕️ Health Assessment")

            st.write(
                "Enter eight health measurements "
                "to generate a prediction."
            )

    with col2:

        with st.container(border=True):

            st.subheader("📊 Prediction Explanation")

            st.write(
                "Understand how each measurement "
                "influenced the model's output."
            )

    st.divider()

    st.info(
        "Select Health Assessment from the sidebar to begin."
    )

    st.caption(
        "Educational machine-learning project. "
        "Not a medical diagnostic system."
    )


# --------------------------------------------------
# HEALTH ASSESSMENT
# --------------------------------------------------

elif page == "Health Assessment":

    st.title("Patient Health Assessment")

    st.write(
        "Enter the patient's health measurements below."
    )

    with st.form("health_form"):

        left, right = st.columns(2)

        with left:

            pregnancies = st.number_input(
                "Pregnancies", 0, 20, 1
            )

            glucose = st.number_input(
                "Glucose (mg/dL)", 0, 300, 120
            )

            bp = st.number_input(
                "Blood Pressure (mmHg)", 0, 200, 70
            )

            skin = st.number_input(
                "Skin Thickness (mm)", 0, 100, 20
            )

        with right:

            insulin = st.number_input(
                "Insulin (mu U/ml)", 0, 900, 80
            )

            bmi = st.number_input(
                "BMI", 0.0, 80.0, 25.0, step=0.1
            )

            dpf = st.number_input(
                "Diabetes Pedigree Function",
                0.0, 3.0, 0.5, step=0.01
            )

            age = st.number_input(
                "Age (years)", 1, 120, 30
            )

        submitted = st.form_submit_button(
            "Generate Prediction",
            width="stretch"
        )

    if submitted:

        patient = pd.DataFrame(
            [[
                pregnancies,
                glucose,
                bp,
                skin,
                insulin,
                bmi,
                dpf,
                age
            ]],
            columns=FEATURES
        )

        try:

            prediction = int(model.predict(patient)[0])

            probability = float(
                model.predict_proba(patient)[0, 1]
            )

            st.session_state["patient"] = patient
            st.session_state["prediction"] = prediction
            st.session_state["probability"] = probability

            st.success("Prediction generated successfully.")

        except Exception as e:

            st.error("Prediction failed.")
            st.exception(e)

    # Display saved prediction after form submission

    if st.session_state["prediction"] is not None:

        st.divider()

        st.subheader("Prediction Result")

        prediction = st.session_state["prediction"]
        probability = st.session_state["probability"]

        if prediction == 1:
            st.error("Model Prediction: Diabetic")
        else:
            st.success("Model Prediction: Non-Diabetic")

        st.metric(
            "Estimated probability for diabetic class",
            f"{probability * 100:.2f}%"
        )

        st.progress(probability)

        st.caption(
            "This is the model's estimated probability, "
            "not a clinically validated personal risk estimate."
        )

        st.warning(
            "This application cannot diagnose or rule out "
            "diabetes. Please consult a healthcare professional."
        )


# --------------------------------------------------
# PREDICTION EXPLANATION
# --------------------------------------------------

elif page == "Prediction Explanation":

    st.title("Why This Prediction?")

    st.write(
        "Explore how the patient's health measurements "
        "influenced the machine-learning prediction."
    )

    if st.session_state["patient"] is None:

        st.warning(
            "Please complete a Health Assessment first."
        )

        st.stop()

    patient = st.session_state["patient"]

    prediction = st.session_state["prediction"]
    probability = st.session_state["probability"]

    if prediction == 1:
        st.error("Model Prediction: Diabetic")
    else:
        st.success("Model Prediction: Non-Diabetic")

    st.metric(
        "Estimated diabetic-class probability",
        f"{probability * 100:.2f}%"
    )

    st.divider()

    # Calculate actual SHAP values

    try:

        transformed = get_transformed_data(patient)

        explainer = shap.TreeExplainer(estimator)

        raw_values = explainer.shap_values(transformed)

        if isinstance(raw_values, list):

            shap_values = np.asarray(raw_values[1])[0]

        else:

            raw_values = np.asarray(raw_values)

            if raw_values.ndim == 3:

                if raw_values.shape[-1] == 2:
                    shap_values = raw_values[0, :, 1]

                elif raw_values.shape[1] == 2:
                    shap_values = raw_values[0, 1, :]

                else:
                    raise ValueError(
                        "Unexpected SHAP output dimensions."
                    )

            else:
                shap_values = raw_values.reshape(-1)

        expected = np.asarray(
            explainer.expected_value
        ).reshape(-1)

        base_value = float(
            expected[1] if len(expected) > 1
            else expected[0]
        )

        if len(shap_values) != len(FEATURES):
            raise ValueError(
                "SHAP feature count does not match model features."
            )

    except Exception as e:

        st.error("Unable to calculate the SHAP explanation.")
        st.exception(e)
        st.stop()

    # Feature contribution table

    explanation = pd.DataFrame({

        "Feature": [
            LABELS[f] for f in FEATURES
        ],

        "Patient Value": [
            float(patient.iloc[0][f]) for f in FEATURES
        ],

        "SHAP Contribution": shap_values

    })

    explanation["Direction"] = np.where(
        explanation["SHAP Contribution"] > 0,
        "Towards diabetic",
        np.where(
            explanation["SHAP Contribution"] < 0,
            "Away from diabetic",
            "Neutral"
        )
    )

    explanation["Absolute Influence"] = np.abs(
        explanation["SHAP Contribution"]
    )

    maximum = explanation["Absolute Influence"].max()

    def get_level(value):

        if maximum == 0:
            return "Low"

        ratio = value / maximum

        if ratio >= 0.65:
            return "High"

        if ratio >= 0.30:
            return "Moderate"

        return "Low"

    explanation["Relative Influence"] = (
        explanation["Absolute Influence"].apply(get_level)
    )

    explanation = explanation.sort_values(
        "Absolute Influence",
        ascending=False
    )

    st.subheader("Individual Feature Explanation")

    st.caption(
        "High, moderate and low indicate relative SHAP "
        "influence within this patient's explanation. "
        "They are not medical severity levels."
    )

    for _, row in explanation.iterrows():

        label = row["Feature"]
        value = row["Patient Value"]
        direction = row["Direction"]
        level = row["Relative Influence"]

        with st.container(border=True):

            col1, col2 = st.columns([2, 1])

            with col1:
                st.write(f"**{label}**")
                st.caption(f"Patient value: {value:g}")

            with col2:

                st.write(f"**{direction}**")
                st.caption(f"{level} relative influence")

    # SHAP bar chart

    st.divider()

    st.subheader("Individual SHAP Contribution Graph")

    graph = explanation.sort_values(
        "SHAP Contribution"
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    colors = [
        "#15976c" if value < 0 else "#df7665"
        for value in graph["SHAP Contribution"]
    ]

    ax.barh(
        graph["Feature"],
        graph["SHAP Contribution"],
        color=colors
    )

    ax.axvline(0, color="black", linewidth=0.8)

    ax.set_xlabel("SHAP contribution to diabetic class")
    ax.set_ylabel("Health measurement")
    ax.set_title("How Each Feature Influenced This Prediction")

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    # SHAP waterfall

    st.divider()

    st.subheader("SHAP Waterfall Explanation")

    try:

        shap_explanation = shap.Explanation(
            values=shap_values,
            base_values=base_value,
            data=transformed[0],
            feature_names=[
                LABELS[f] for f in FEATURES
            ]
        )

        plt.figure(figsize=(9, 5))

        shap.plots.waterfall(
            shap_explanation,
            max_display=8,
            show=False
        )

        st.pyplot(plt.gcf())
        plt.close()

    except Exception as e:

        st.warning(
            "The SHAP contribution graph is available, "
            "but the waterfall graph could not be displayed."
        )

        st.exception(e)

    st.caption(
        "SHAP explains the model's use of input measurements. "
        "It does not establish medical causation."
    )
