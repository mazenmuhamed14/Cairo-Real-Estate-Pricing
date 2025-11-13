# 🏙️ Cairo Real Estate Pricing – PropMatch Egypt

## 📋 Project Overview
This project was developed for **PropMatch Egypt**, a real estate brokerage operating across Cairo and Giza.  
The goal is to build a **data-driven apartment pricing model** for **2–3 bedroom apartments in New Cairo**,  
helping junior sales agents estimate fair market prices within ±EGP 150,000 accuracy.

---

## 🚀 Project Structure
```
Case_Study/
│
├── data/
│   ├── cairo_real_estate_dataset.csv
│   ├── processed_train.csv
│   └── processed_test.csv
│
├── models/
│   ├── preprocessor.joblib
│   └── linear_regression.joblib
│   └── gradient_boosting.joblib
│   └── random_forest.joblib
│
|
│
├── data_processing.py
├── train.py
├── evaluate.py
├── run_mlflow.py
├── requirements.txt
└── README.md
```

---

## ⚙️ How to Run

### 1️⃣ Install dependencies
```bash
pip install -r requirements.txt
```

### 2️⃣ Run preprocessing
```bash
python src/data_processing.py
```

### 3️⃣ Train models
```bash
python src/train.py
```

### 4️⃣ Log models with MLflow
```bash
python run_mlflow.py
```

### 5️⃣ Launch MLflow UI
```bash
mlflow ui
```
Then open your browser at **http://127.0.0.1:5000**

---

## 📊 Model Performance

| Model               | MAE (EGP) | RMSE (EGP) | R²    |
|---------------------|------------|-------------|-------|
| Linear Regression   | 137,791    | 190,650     | 0.973 |
| Random Forest       | 51,174     | 99,380      | 0.993 |
| Gradient Boosting   | 53,924     | 72,478      | 0.996 |

---

## 🧠 Key Takeaways
- The **Gradient Boosting** model achieved the best overall accuracy.
- **MLflow** was used for model tracking, comparison, and experiment management.
- The pipeline is modular and reproducible — ready for deployment or integration with APIs.

---

## 👨‍💻 Author
Developed by **Mazen Mohmaed**  
DEPI Machine Learning Case Study – 2025
