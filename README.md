# ✈️ Airline Satisfaction Classification – ML Pipelines with ZenML & MLflow

This project applies **machine learning pipelines** to the [Airline Passenger Satisfaction Dataset](https://www.kaggle.com/datasets/sjleshrac/airlines-dataset) from Kaggle.
The goal: build a **reproducible, modular ML system** that can track experiments, manage models, and prepare for deployment.

---

## 🔧 Tech Stack

* **ZenML** – Pipeline orchestration
* **MLflow** – Experiment tracking & model registry
* **scikit-learn** – Model building
* **pandas, numpy** – Data preprocessing & manipulation
* **Docker** – Reproducibility

---

## 📂 Project Structure

```
├── pipelines/          # ZenML pipelines
│   ├── training.py     # Training pipeline
│   ├── deployment.py   # Deployment pipeline
├── steps/              # Modular steps (data, model, evaluation)
├── experiments/        # MLflow tracking
├── requirements.txt
└── README.md
```

---

## 📌 Pipelines

### 1. Training Pipeline

* Data ingestion & preprocessing
* Model training (with modular strategy design for flexibility)
* Evaluation & metrics logging (MLflow)

### 2. Deployment Pipeline

* Fetch best model from MLflow registry
* Deployment-ready packaging

---

## 📊 Pipeline Architecture

![Pipeline Structure](https://drive.google.com/file/d/1kfLQjaEiCo52dWEl3I07IOrM2yJoFdXm/view?usp=drive_link)

---

## 🚀 Getting Started

1. Clone the repository

   ```bash
   git clone https://github.com/yourusername/airline-ml-pipelines.git
   cd airline-ml-pipelines
   ```

2. Install dependencies

   ```bash
   pip install -r requirements.txt
   ```

3. Run ZenML initialization

   ```bash
   zenml init
   ```

4. Start MLflow tracking server

   ```bash
   mlflow ui
   ```

5. Run the training pipeline

   ```bash
   python pipelines/training.py
   ```

---

## 📚 Key Learnings

* Designing **modular ML pipelines** with ZenML
* Applying the **Strategy Design Pattern** for flexible modeling
* Tracking experiments & managing models with MLflow
* Structuring pipelines for **scalability and reproducibility**

---

## 🤝 Contributing

Open to feedback and suggestions!

---

## 📜 License

MIT License
