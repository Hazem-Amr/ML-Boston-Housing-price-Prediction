# Boston Housing Price Predictor

This repository contains machine learning models and applications for predicting Boston housing prices using three main features: `RM` (Average rooms), `LSTAT` (% lower-status workers), and `PTRATIO` (Student-to-teacher ratio).

## Repository Structure

```text
ML Boston Housing price Prediction/
├── boston_housing_app/
│   ├── backend/
│   │   ├── app.py            ← Flask REST API
│   │   └── requirements.txt
│   └── frontend/
│       ├── index.html        ← Single-page application
│       ├── css/style.css     ← Theme styles
│       └── js/main.js        ← API calls & dynamic charts
├── app.py                    ← Streamlit Web Dashboard
├── boston_housing.ipynb      ← Notebook for answering questions
├── boston_housing_model.ipynb← Main ML model training pipeline
├── housing.csv               ← Dataset
└── visuals.py                ← Helper script for data visualization
```

## Project Components

### 1. Model Training & Analysis (Notebooks)
- **`boston_housing_model.ipynb`**: This notebook contains the data exploration, feature analysis, and the machine learning model training pipeline that are used to power both the Streamlit and Fullstack applications. Four models are explored: Linear Regression, Decision Tree (GridSearchCV), Random Forest, and Gradient Boosting.
- **`boston_housing.ipynb`**: This notebook is specifically designated for answering questions related to the dataset and the project.

### 2. Streamlit Web Dashboard (`app.py`)
An interactive web application built with Streamlit that exposes the models from the notebooks in an easy-to-use visual dashboard.

**How to run the Streamlit App:**
1. Open your terminal in the root folder.
2. Run the following command:
   ```bash
   python -m streamlit run app.py
   ```
3. A new browser window should automatically open pointing to `http://localhost:8501`.

### 3. Fullstack Web Application (`boston_housing_app`)
A complete modern fullstack web application for Boston Housing price prediction featuring a dark glassmorphism theme and Chart.js analytics.

**Architecture:**
- **Backend**: Flask (Python) REST API serving 4 ML models trained on startup.
- **Frontend**: Vanilla HTML/CSS/JS single-page app with animated sliders and dynamic charts.

**How to run the Fullstack App:**
1. **Start the backend server:**
   Open a terminal and navigate to the backend directory, then run the Flask app:
   ```bash
   cd boston_housing_app/backend
   pip install -r requirements.txt
   python app.py
   ```
   The server will run at `http://127.0.0.1:5000`.

2. **Open the frontend:**
   Simply double-click `boston_housing_app/frontend/index.html` to open it in any web browser.
   Alternatively, serve it with a simple Python HTTP server:
   ```bash
   cd boston_housing_app/frontend
   python -m http.server 8080
   ```
   Then open `http://localhost:8080` in your browser.

---

## Model Performance Overview
Based on the `boston_housing_model.ipynb` pipeline, here are the metrics for the models predicting MEDV (home price):

| Model | R² Score | RMSE | MAE |
|---|---|---|---|
| **Random Forest** ⭐ | **0.8597** | $55.5K | $42.8K |
| Decision Tree | 0.8440 | $58.6K | $45.2K |
| Gradient Boosting | 0.8368 | $59.9K | $46.8K |
| Linear Regression | 0.6911 | $82.4K | $64.3K |
