# 🩺 DiaPredict

**Turning health parameters into diabetes risk predictions with explainable machine learning.**

`Python` · `Scikit-learn` · `Random Forest` · `SHAP` · `Streamlit`

---

## 📌 01. What is this?

Diabetes risk assessment involves understanding multiple health parameters rather than looking at a single measurement. Machine learning can help identify patterns in these parameters, but a prediction alone does not explain why a particular result was generated.

DiaPredict is an interactive diabetes risk assessment application that uses an optimized Random Forest classifier to estimate the likelihood of diabetes from eight health-related parameters.

It goes beyond prediction by integrating SHAP to explain which features influenced the result, displaying the estimated probability, and presenting the outcome through Low, Medium, and High risk categories.

---

## ✨ 02. Features

| Feature | Description |
|---|---|
| 🩺 Diabetes Prediction | Estimates diabetes likelihood using eight health parameters. |
| 🚦 Risk Assessment | Displays Low, Medium, and High risk categories. |
| 📊 Prediction Probability | Shows the model's estimated probability. |
| 🌳 Random Forest | Uses multiple decision trees for classification. |
| 🧠 SHAP Explainability | Explains individual prediction results. |
| 📈 Feature Importance | Shows the influence of input features. |
| 💻 Interactive Dashboard | Provides a simple health assessment interface. |

---

## ⚙️ 03. How it works

The application follows a simple workflow from user input to prediction and explanation.

```mermaid
flowchart TD
    A["👤 User"] --> B["🩺 Health Parameters"]
    B --> C["Input Processing"]
    C --> D["🌳 Random Forest Model"]
    D --> E["Diabetes Prediction"]
    D --> F["Prediction Probability"]
    E --> G["🚦 Risk Assessment"]
    F --> G
    D --> H["🧠 SHAP Analysis"]
    G --> I["📊 Results Dashboard"]
    H --> I
```

### Prediction workflow

1. **Input:** User enters eight health-related parameters.
2. **Processing:** The trained model receives the input.
3. **Classification:** Multiple decision trees analyze the input.
4. **Aggregation:** Tree predictions are combined to produce the final output.
5. **Risk assessment:** The application assigns a configured risk category.
6. **Explanation:** SHAP analyzes the contribution of individual features.

---

## 🌳 04. Random Forest – How it works

Random Forest is an ensemble learning algorithm that combines multiple decision trees to generate predictions.

```mermaid
flowchart TD
    A["Health Parameters"] --> B["Random Forest Classifier"]
    B --> C["Decision Tree 1"]
    B --> D["Decision Tree 2"]
    B --> E["Decision Tree 3"]
    B --> F["Additional Trees"]
    C --> G["Individual Predictions"]
    D --> G
    E --> G
    F --> G
    G --> H["Majority Voting / Probability Aggregation"]
    H --> I["Final Prediction"]
```

- Each tree independently analyzes the input.
- Individual class predictions are combined using majority voting.
- Tree probabilities are aggregated to estimate prediction probability.
- The final output is used by the application for risk assessment.

---

## 🚦 05. Risk Assessment

DiaPredict presents the estimated probability using three risk categories.

| Category | Interpretation |
|---|---|
| 🟢 Low | Lower estimated diabetes probability |
| 🟡 Medium | Intermediate estimated diabetes probability |
| 🔴 High | Higher estimated diabetes probability |

The categories are based on probability thresholds configured in the application. They are informational indicators, not clinical diagnostic categories.

---

## 🧠 06. Explainable AI – SHAP

A prediction tells us what the model decided. SHAP helps explain why.

DiaPredict integrates SHAP (SHapley Additive exPlanations) to understand the contribution of individual health parameters.

**What it explains:**

- **Feature contribution:** Which health parameters influenced a prediction.
- **Positive and negative impact:** Whether a feature pushes the model output towards or away from the diabetes prediction.
- **Global importance:** Which features have greater influence across predictions.
- **Individual explanation:** What contributed to a particular prediction.

---

## 📈 07. Model & Performance

**Final algorithm:** Optimized Random Forest Classifier.

Two classification algorithms were evaluated during development:

- Logistic Regression
- Random Forest Classifier

Random Forest was selected as the final model.

**Test performance:** 95% accuracy · 87.91% precision · 85.70% recall · 84.18% F1-score

*Evaluated on a held-out test dataset.*

---

## 📂 08. Dataset

**PIMA Indians Diabetes Dataset**

- Total records: 768
- Input features: 8
- Target variable: `Outcome`

### Input features

| Feature | Description |
|---|---|
| Pregnancies | Number of pregnancies |
| Glucose | Plasma glucose concentration |
| Blood Pressure | Diastolic blood pressure |
| Skin Thickness | Triceps skinfold thickness |
| Insulin | 2-hour serum insulin |
| BMI | Body mass index |
| Diabetes Pedigree Function | Diabetes-related family history indicator |
| Age | Age in years |

**Target variable:**
- `0` – Non-diabetic
- `1` – Diabetic

---

## 🛠️ 09. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core development |
| Scikit-learn | Machine learning |
| Random Forest | Classification |
| Pandas & NumPy | Data processing |
| SHAP | Explainable AI |
| Matplotlib | Visualization |
| Streamlit | Web application |
| Joblib | Model serialization |

---

## 📁 10. Project Structure

```text
DiaPredict/
│
├── .streamlit/
│   └── config.toml
│
├── app.py
├── train_model.py
├── Diabetes_Prediction_XAI.ipynb
├── diabetes.csv
├── final_diabetes_model.joblib
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🚀 11. Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/UtkarshChandurkar/-DiaPredict-Diabetes-Risk-Assessment.git
cd -DiaPredict-Diabetes-Risk-Assessment
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

Open the application at `http://localhost:8501`.

---

## 🔭 12. Roadmap

- [ ] Improve model recall and generalization.
- [ ] Experiment with additional classification algorithms.
- [ ] Enhance prediction explainability.
- [ ] Deploy the application online.

---

## ⚠️ Disclaimer

DiaPredict is an academic machine learning project intended for educational purposes. It is not a medical diagnostic tool and should not replace professional medical advice or clinical testing.