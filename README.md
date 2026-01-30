# 🌍 Energy Analytics Dashboard  
A full-stack interactive analytics platform built with **Streamlit**, featuring:  
- ✔ Energy data exploration  
- ✔ Global map visualization  
- ✔ Forecasting  
- ✔ ML-based predictions  
- ✔ Auto insights  
- ✔ Clustering  
- ✔ Scenario simulation  
- ✔ Generative AI Chat (Gemini)  
- ✔ Professional Welcome Page with Login & Register  
- ✔ Local user authentication system  

---

## 📌 Features

### 🔐 Authentication
- Professional welcome page with **background hero banner**  
- Local user login & registration  
- Password rules (uppercase, symbol, number, length)  
- SHA-256 password hashing  
- Users stored in `dashboards/users.json`

### 📊 Data Analytics
- Explore OWID global energy dataset  
- Filtering, interactive charts (Plotly)  
- Global top 10 summaries  
- Download CSV exports  

### 🗺️ Maps & Visualization
- Global choropleth maps  
- Trend analysis  
- Multi-country comparison  

### 🔮 Forecasting
- Time-series forecasting  
- Model comparison  
- Predictions visualization  

### 🤖 AI Chat (Gemini)
- Natural language Q&A on dataset  
- Gemini API integration  
- Falls back to snippet retrieval if no key present  

### 📈 Machine Learning
- Regression models  
- Preprocessing  
- Handling NaNs (imputers recommended)  
- Visual output  

### 🌀 Clustering
- KMeans clustering (with preprocessing)  
- Country segment visualization  

### 🧪 Scenario Simulator
- What-if analysis  
- Adjustable parameters  

---

# 🛠️ Installation Guide

## 1️⃣ Clone the project
```bash
git clone <your-repo-url>
cd energy-project

python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install google-genai
pip install google-genai faiss-cpu
pip install google-genai faiss-cpu scikit-learn
setx GOOGLE_API_KEY "ya29...." #optional if not working
streamlit run dashboards/streamlit_app.py




