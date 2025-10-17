# 🏥 NHS Care Navigator

An AI-powered NHS patient support app built with **Streamlit**, **scikit-learn**, and real NHS data.  
It helps patients understand **realistic waiting times**, **identify urgent cases**, and **find faster care options** — with empathy and simplicity.

---

## 🚀 Features

✅ **Minimal Questions** – Users enter just a few key details  
🤖 **AI-Powered Predictions** – Random Forest model estimates waiting times (in weeks)  
📍 **Personalized Results** – Tailored to specialty and NHS region  
⚡ **Alternative Pathways** – Shows faster options (self-referral, nearby trusts, etc.)  
✉️ **GP Letter Generator** – Automatically creates a professional letter for escalation  
📊 **Action Plan** – Step-by-step guidance for next actions  

---

## 🧠 Model Overview

The backend uses a **dual-model system**:

| Model | Purpose | Algorithm | Output |
|-------|----------|------------|--------|
| Wait Time Predictor | Estimate wait time by specialty/region | Random Forest Regressor | Predicted wait (weeks) |
| Patient Segmentation | Identify risk/urgency profiles | K-Means Clustering | 5–6 patient clusters |

Trained on synthetic data augmented with **NHS Digital API (ODS)** lookups.

Artifacts saved in `/models/`:
- `wait_time_model.joblib`
- `specialty_encoder.joblib`
- `region_encoder.joblib`
- `model_metadata.json`

---

## 🖥️ Run Locally

1. **Clone the repo**
   ```bash
   git clone https://github.com/<your-username>/nhs-care-navigator.git
   cd nhs-care-navigator
# nhs_care_navigator
