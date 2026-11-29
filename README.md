# EV Battery Range Prediction

A beginner-friendly regression project that predicts an electric vehicle's rated range (km) from its technical specifications.

## Dataset

Kaggle: [Electric Vehicle Specifications Dataset (2025) by Urvish Ahir](https://www.kaggle.com/datasets/urvishahir/electric-vehicle-specifications-dataset-2025)

The Kaggle dataset is licensed CC BY 4.0. Please retain attribution to the dataset creator and review the license terms.

### Add the Kaggle dataset
1. Open the Kaggle link above and download the CSV.
2. Extract it if it downloads as a ZIP.
3. Copy `electric_vehicles_spec_2025.csv` into this project's `data` folder.
4. Run `python train_model.py` again. The script automatically prefers the Kaggle CSV when it is present.

The included `data/ev_demo_data.csv` is **synthetic demonstration data**, not the Kaggle dataset. It lets you run the app immediately while you download the real dataset. Do not report metrics from demo data as real-world model performance.

## Windows setup (PowerShell)

Open PowerShell inside the extracted project folder:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

If PowerShell blocks activation, run this once in the same terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Then open the local Streamlit URL printed in the terminal (usually http://localhost:8501).

## Project workflow

1. Load the CSV with Pandas.
2. Remove duplicate rows and rows without the target `range_km`.
3. Impute missing numeric and categorical values.
4. One-hot encode categorical features.
5. Split data into train and test sets.
6. Train Random Forest and Extra Trees regressors.
7. Compare MAE, RMSE and R².
8. Save the best model with Joblib.
9. Use Streamlit to enter specifications and predict range.

## Important limitation

The Kaggle file contains vehicle specifications and rated range. It does not provide live trip telemetry such as traffic, weather, road slope, current state of charge or driving style. Therefore, this project predicts the dataset's rated range, not the remaining range of a specific EV during a live journey. For real-world remaining-range prediction, use a dataset containing trip-level or battery telemetry data.

## Folder structure

```text
EV_Battery_Range_Prediction/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── data/
│   └── ev_demo_data.csv
├── models/
└── outputs/
```

## Suggested resume description

Built a regression-based EV range prediction application using Python, Pandas and Scikit-learn. Compared Random Forest and Extra Trees models using MAE, RMSE and R², and deployed the selected model through a Streamlit interface.


## Pre-trained model

This project includes `models/model.pkl`, a pre-trained Random Forest model built using the included synthetic demo data. The Streamlit app loads this file. Add the Kaggle CSV and run `python train_model.py` to train on the real dataset and refresh `model.pkl`.
