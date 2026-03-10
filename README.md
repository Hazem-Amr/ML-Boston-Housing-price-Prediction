# Boston Housing Price Prediction

This repository contains machine learning models and applications for predicting Boston housing prices using features like `RM` (Average number of rooms per dwelling), `LSTAT` (% of lower-status workers in the neighbourhood), and `PTRATIO` (Student-to-teacher ratio).

## Repository Overview

### Root Directory
- **`boston_housing_model.ipynb`**: This notebook contains the data exploration, feature analysis, and the machine learning model training pipeline that are used to power both the Streamlit and Fullstack applications. Four models are explored: Linear Regression, Decision Tree (GridSearchCV), Random Forest, and Gradient Boosting.
- **`boston_housing.ipynb`**: This notebook is specifically designated for answering questions related to the dataset and the project.
- **`app.py`**: A complete **Streamlit** interactive web application that exposes the models from the notebooks in an easy-to-use visual dashboard.
- **`housing.csv`**: The main dataset used to train and test the models.
- **`visuals.py`**: A helper script utilized in the notebooks containing functions for visualizing the data and model metrics.

### `boston_housing_app` Directory
This directory contains a complete **Full-stack Web Application** alternative to the Streamlit app. It has separate backend and frontend modules.
- **`backend/`**: A Flask REST API that trains the models on startup and serves predictions and data via HTTP endpoints.
- **`frontend/`**: An interactive HTML/CSS/JS web dashboard that communicates with the Flask backend.

---

## Getting Started

### 1. How to run the Streamlit App
The Streamlit app is located in the root folder (`app.py`) and allows you to interactively experiment with room values, LSTAT, and PTRATIO.

To run the Streamlit app:
1. Open your terminal in the root folder (`ML Boston Housing price Prediction`).
2. Make sure you have the required dependencies installed (`streamlit`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`).
3. Run the following command:
   ```bash
   streamlit run app.py
   ```
4. A new browser window should automatically open pointing to `http://localhost:8501`.

### 2. How to run the Fullstack App (`boston_housing_app`)
The full-stack application includes a Flask REST API and a beautifully designed web dashboard. You must run the backend and the frontend separately.

#### Running the Backend (Flask API)
1. Open a new terminal and navigate to the backend directory:
   ```bash
   cd boston_housing_app/backend
   ```
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Start the Flask server:
   ```bash
   python app.py
   ```
4. The server will launch and bind to `http://localhost:5000` or `http://0.0.0.0:5000`.

#### Running the Frontend (Web Dashboard)
Since the frontend consists of static files, you can run it using any simple web server, or directly open the HTML file.

**Option A: Simple HTTP Server**
1. Open another terminal and navigate to the frontend directory:
   ```bash
   cd boston_housing_app/frontend
   ```
2. Start a Python HTTP server:
   ```bash
   python -m http.server 8000
   ```
3. Open your browser and navigate to `http://localhost:8000` (or `http://localhost:8000/index.html`).

**Option B: Direct File Open**
* Simply double-click the `index.html` file located in `boston_housing_app/frontend` to open it in your default web browser.
