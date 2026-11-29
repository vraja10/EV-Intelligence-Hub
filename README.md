# ⚡ EV Intelligence Hub
### Electric Vehicle Battery Range Prediction Using Machine Learning

EV Intelligence Hub is an interactive Machine Learning application that predicts the estimated driving range (in kilometers) of an Electric Vehicle (EV) based on its technical specifications.

Built using Python, Pandas, Scikit-learn, and Streamlit, this project demonstrates an end-to-end Machine Learning workflow, from data preprocessing and model training to interactive predictions.

## 🚀 Features

- Predict estimated EV driving range in kilometers.
- Interactive Streamlit dashboard.
- Data cleaning and preprocessing.
- Exploratory Data Analysis (EDA).
- Machine Learning model training.
- Random Forest and Extra Trees model comparison.
- Model evaluation using MAE, RMSE, and R².
- Best-performing model saved using Joblib.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning |
| Joblib | Model saving |
| Streamlit | Web application |

## 📂 Dataset

**Dataset:** Electric Vehicle Specifications Dataset (2025)

**Source:** [Kaggle – Electric Vehicle Specifications Dataset](https://www.kaggle.com/datasets/urvishahir/electric-vehicle-specifications-dataset-2025)

The project uses a small demonstration dataset of approximately 180 records.

**Note:** The dataset is synthetic/demo data. Model performance should not be interpreted as real-world EV prediction accuracy.

## 🔄 Machine Learning Workflow

1. Load and understand the dataset.
2. Check missing values and duplicate records.
3. Perform data cleaning and preprocessing.
4. Conduct Exploratory Data Analysis.
5. Select relevant features.
6. Encode categorical variables.
7. Split the dataset into training and testing sets.
8. Train Random Forest and Extra Trees models.
9. Evaluate and compare model performance.
10. Save the best-performing model.
11. Build an interactive Streamlit application.

## 📊 Model Performance

The following results were obtained during the demonstration experiment:

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Random Forest | 24.40 | 31.82 | 0.946 |
| Extra Trees | 17.83 | 23.68 | 0.970 |

**Best Model:** Extra Trees Regressor

*These results are based on the small synthetic demonstration dataset and may vary with different data splits.*

## 💻 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/vraja10/EV-Intelligence-Hub.git
```

### 2. Navigate to the Project Folder

```bash
cd EV-Intelligence-Hub
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Environment (Windows)

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Train the Machine Learning Model

```bash
python train_model.py
```

### 7. Run the Streamlit Application

```bash
streamlit run app.py
```

Open your browser:

```text
http://localhost:8501
```

## 📁 Project Structure

```text
EV-Intelligence-Hub/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
│
├── data/
│   └── ev_demo_data.csv
│
├── models/
│   └── ev_range_model.joblib
│
└── outputs/
```

*The structure above is illustrative; adjust it to match the actual repository files.*

## 🔮 Future Improvements

- Integrate larger real-world EV datasets.
- Add more Machine Learning algorithms.
- Perform hyperparameter tuning.
- Add feature importance visualization.
- Improve dashboard design and user experience.
- Deploy the application online.
- Add explainable AI using SHAP.

## ⚠️ Limitations

The application estimates EV range using technical specifications. Actual driving range can vary depending on weather, road conditions, traffic, battery health, and driving behavior.

This project is intended for educational and demonstration purposes.

## 👨‍💻 Author

**Raja Mohan Reddy V.**

GitHub: [https://github.com/vraja10](https://github.com/vraja10)

---

⭐ If you find this project useful, consider giving the repository a star!