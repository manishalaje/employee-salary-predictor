# Employee Income Classification

A machine-learning project that classifies whether an individual's recorded income is below or at/above the **$50K threshold**, using demographic and employment-related features from the repository's Adult-style dataset.

> This is a supervised classification exercise on a supplied dataset. Its reported results should not be interpreted as a salary valuation tool or a guarantee of performance on new populations.

## Dataset

- File: `adult 3.csv`
- Example input features: age, workclass, education, occupation and hours worked per week.
- Target: income class (`<50K` or `>=50K`).

## Models compared

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Random Forest
- Multi-Layer Perceptron (MLP)

## Workflow

1. Load and inspect the dataset.
2. Clean and prepare categorical and numerical features.
3. Encode categorical variables and scale features where required.
4. Train the four classifiers.
5. Compare their reported classification accuracy.

## Reported results

| Model | Accuracy |
|---|---:|
| Logistic Regression | 82.02% |
| K-Nearest Neighbors | 82.69% |
| Random Forest | **85.35%** |
| Multi-Layer Perceptron | 85.31% |

These are the results recorded for this project's evaluation setup. They are not independently benchmarked or a measure of fairness, calibration, or real-world generalization.

## Run the Streamlit application

```bash
pip install -r requirements.txt
streamlit run streamlit_salary_app.py
```

The app supports dataset upload, manual feature entry and prediction display.

## Repository files

- `streamlit_salary_app.py` — interactive Streamlit interface.
- `Employee_Salary_Predictor_App.py` — supporting application script.
- `adult 3.csv` — project dataset.
- `requirements.txt` — Python dependencies.

## Author

**Manish A M**  
Computer Science and Engineering  
Acharya Institute of Technology
