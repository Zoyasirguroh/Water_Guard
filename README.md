# WaterGuard — Potable Water Quality Predictor

**UG Project 2025-26 | The Oxford College of Science**
**Student:** Mohammed Hasan A (U03MS23S0113)
**Guide:** Sneha S

---

## What is WaterGuard?

WaterGuard is a web application that uses Machine Learning to predict whether a water sample is **safe to drink (Potable)** or **Hazardous** based on 9 chemical measurements. You enter the water's test readings into a form, and the app tells you instantly if the water is safe — along with a confidence score, a risk breakdown per parameter, and a downloadable PDF certificate for safe samples.

---

## What You Need Before Starting

Make sure the following are installed on your computer:

### 1. Python
WaterGuard runs on Python. You need **Python 3.9 or higher**.

- Download it from: https://www.python.org/downloads/
- During installation, **tick the box that says "Add Python to PATH"** — this is important.
- To check Python is installed, open a terminal and type:
  ```
  python --version
  ```
  You should see something like `Python 3.11.0`.

### 2. pip (Python's package installer)
pip usually comes with Python. Check it with:
```
pip --version
```

### 3. A terminal / command prompt
- On **Windows**: press `Win + R`, type `cmd`, press Enter
- On **Mac**: open the **Terminal** app
- On **Linux**: open your terminal

---

## Step-by-Step Setup

### Step 1 — Download the project

If you received the project as a ZIP file, extract it to a folder on your computer. For example:
```
C:\Users\YourName\Documents\Water_Guard
```

If you are cloning from Git:
```
git clone <repo-url>
cd Water_Guard
```

### Step 2 — Open a terminal in the project folder

Navigate into the project folder using the terminal:
```
cd C:\Users\YourName\Documents\Water_Guard
```
Replace the path with wherever you saved the project.

### Step 3 — Install the required libraries

Run this command to install everything the project needs:
```
pip install flask xgboost scikit-learn pandas numpy reportlab
```

This may take a few minutes. Wait until it finishes.

> If you see a "permission denied" error on Mac/Linux, try: `pip install --user flask xgboost scikit-learn pandas numpy reportlab`

### Step 4 — Train the ML model

The machine learning model needs to be trained before the app can run. Do this once:
```
python train_model.py
```

This reads the water dataset and creates two files inside the `models/` folder:
- `xgb_water_model.pkl` — the trained model
- `feature_names.pkl` — the list of features

You should see output like:
```
Training XGBoost model...
Model saved to models/xgb_water_model.pkl
```

> You only need to run this once. After the model files exist, you can skip this step next time.

### Step 5 — Run the application

```
python app.py
```

You should see:
```
* Running on http://127.0.0.1:5000
```

### Step 6 — Open in your browser

Open your web browser (Chrome, Firefox, Edge, etc.) and go to:
```
http://localhost:5000
```

The WaterGuard app should load.

---

## How to Use the App

### Logging In
- Click **Login** in the navigation bar.
- Use the default admin account:
  - **Username:** `admin`
  - **Password:** `admin123`
- Or click **Register** to create your own account.

### Testing Water Quality
1. After logging in, click **Predict** in the navigation bar.
2. Enter the 9 water quality parameter values into the form.
3. Click **Submit** — the app will show you whether the water is Potable or Hazardous, along with a confidence percentage and a breakdown of each parameter against WHO safety limits.

### Downloading a Certificate
- If the water is predicted as **Potable**, a **Download Certificate** button will appear on the result page.
- This downloads a professional PDF certificate you can save or print.

### Viewing Trends
- The **Trends** page shows charts of all your past predictions over time.

### Admin Dashboard
- Log in as `admin` and click **Admin** in the navigation bar.
- You can see all users, all predictions made across the system, and daily stats.

---

## Project Structure

```
Water_Guard/
├── app.py                  # Main web application (all pages and logic)
├── train_model.py          # Script to train the ML model
├── requirements.txt        # List of required Python packages
├── data/
│   └── water_potability.csv    # Dataset used for training (3,276 samples)
├── models/
│   ├── xgb_water_model.pkl     # Trained model (created after running train_model.py)
│   └── feature_names.pkl       # Feature names (created after running train_model.py)
├── static/
│   └── css/
│       └── style.css           # Stylesheet for the app
├── templates/
│   ├── base.html           # Base layout (navbar, footer)
│   ├── home.html           # Home page
│   ├── about.html          # About page
│   ├── predict_form.html   # Water quality input form
│   ├── result.html         # Prediction result page
│   ├── trends.html         # Trend charts page
│   ├── certificate.html    # Certificate preview page
│   ├── login.html          # Login page
│   ├── register.html       # Register page
│   └── admin.html          # Admin dashboard
└── README.md
```

---

## App Pages and Their URLs

Once the app is running, these are all the pages you can visit:

| Page | URL | Who Can Access |
|------|-----|----------------|
| Home | http://localhost:5000/ | Everyone |
| About | http://localhost:5000/about | Everyone |
| Login | http://localhost:5000/login | Everyone |
| Register | http://localhost:5000/register | Everyone |
| Predict (form) | http://localhost:5000/predict | Logged-in users |
| Trends & Charts | http://localhost:5000/trends | Logged-in users |
| Admin Dashboard | http://localhost:5000/admin | Admin only |

---

## Common Problems and Fixes

**"ModuleNotFoundError: No module named 'flask'"**
You haven't installed the libraries yet. Run:
```
pip install flask xgboost scikit-learn pandas numpy reportlab
```

**"FileNotFoundError: models/xgb_water_model.pkl"**
You haven't trained the model yet. Run:
```
python train_model.py
```

**"Address already in use" or port 5000 is busy**
Another program is using port 5000. Either close that program, or run the app on a different port:
```
python app.py --port 5001
```
Then open http://localhost:5001 instead.

**The page loads but looks broken (no styling)**
Make sure the `static/css/style.css` file exists. The CSS file handles all the visual styling.

**"python is not recognized" on Windows**
Python was not added to PATH during installation. Re-install Python and make sure to tick "Add Python to PATH".

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| Web Framework | Flask (Python) |
| ML Model | XGBoost Classifier |
| Frontend | HTML, CSS, Chart.js |
| PDF Generation | ReportLab |
| Dataset | Kaggle Water Potability Dataset |
| Model Accuracy | ~85% |

---

## Water Quality Parameters

The app checks these 9 parameters against WHO (World Health Organization) safe drinking water limits:

| Parameter | Safe Range |
|-----------|------------|
| pH Level | 6.5 – 8.5 |
| Hardness | 0 – 300 mg/L |
| Total Dissolved Solids | 0 – 30,000 mg/L |
| Chloramines | 0 – 7 mg/L |
| Sulfate | 0 – 350 mg/L |
| Conductivity | 0 – 500 μS/cm |
| Organic Carbon | 0 – 15 mg/L |
| Trihalomethanes | 0 – 80 μg/L |
| Turbidity | 0 – 4 NTU |
