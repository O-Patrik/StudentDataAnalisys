<div align="center">

# EduPredict AI

### Student Performance Analytics & Machine Learning

An interactive data analytics platform for exploring academic performance, comparing regression models and predicting student exam scores.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=flat-square&logo=plotly&logoColor=white)

[Overview](#overview) · [Machine Learning](#machine-learning) · [Getting Started](#getting-started) · [Project Structure](#project-structure)

</div>

---

## Overview

**EduPredict AI** combines exploratory data analysis, supervised machine learning and interactive data visualization in a single Python application. It investigates the relationships between academic, lifestyle and environmental factors and student exam performance.

The project evolved from an initial Random Forest classification experiment into a modular regression-based system with automated model selection, reproducible evaluation and a browser-based dashboard. Rather than relying on a single algorithm, the application compares several models and uses the best-performing candidate to generate numerical score estimates.

## Key Features

| Module | Capabilities |
| :--- | :--- |
| **Overview** | Dataset statistics, exam score distributions, study-time trends and data quality indicators. |
| **Data Explorer** | Interactive filters, scatter plots, categorical comparisons, correlation heatmaps and CSV export. |
| **Model Laboratory** | Cross-validation, model comparison, test metrics, residual analysis and permutation feature importance. |
| **Student Prediction** | Interactive student profile form, estimated exam score and independent what-if scenarios. |
| **Batch Prediction** | CSV upload, multiple student predictions, input template and downloadable results. |

Additional features include automated preprocessing, dataset validation, cached model training and a synthetic demonstration mode when the original dataset is unavailable.

## Machine Learning

### Regression models

The application evaluates three predictive algorithms and a statistical baseline:

| Model | Approach | Configuration |
| :--- | :--- | :--- |
| **Ridge Regression** | Regularized linear regression | `alpha=1.0` |
| **Random Forest Regressor** | Ensemble learning / bagging | 150 trees, `min_samples_leaf=3`, `max_features=0.85` |
| **Gradient Boosting Regressor** | Ensemble learning / boosting | 150 trees, depth 3, learning rate 0.05 |
| **Dummy Regressor** | Median baseline | `strategy="median"` |

The median baseline provides a reference against which the more complex models can be assessed. The candidate with the lowest mean cross-validation MAE is selected automatically, including the baseline if it performs best. Predictions come from the selected model, not an average of the candidates.

### Training pipeline

```mermaid
flowchart TD
    A[Student Performance Dataset] --> B[Schema Validation and Cleaning]
    B --> C[80 / 20 Train-Test Split]
    C --> D[80% Training Set]
    C --> E[20% Held-out Test Set]
    D --> F[Preprocessing Pipeline]
    F --> G[5-Fold Cross-Validation]
    G --> H[Compare Regression Models]
    H --> I[Select Lowest CV MAE and Refit]
    I --> J[Final Model Evaluation]
    E --> J
    I --> K[Single and Batch Predictions]
    K --> L[What-if Analysis]
```

Preprocessing is implemented using scikit-learn pipelines and column transformers. Numerical features are imputed using the median and standardized; categorical features are imputed using the most frequent category and one-hot encoded. Preprocessing is fitted within each training fold to reduce data leakage. A fixed random seed (`42`) makes the train-test split and cross-validation reproducible.

### Evaluation metrics

| Metric | Interpretation |
| :--- | :--- |
| **MAE** — Mean Absolute Error | Average absolute prediction error in exam score points. Lower is better. |
| **RMSE** — Root Mean Squared Error | Error metric that penalizes larger deviations more strongly. Lower is better. |
| **R²** — Coefficient of Determination | Measures predictive fit relative to a mean-based reference. Higher is better; negative values are possible. |

Model selection is performed on the training set using five-fold cross-validation. Final performance is measured on the held-out test set. The dashboard calculates and displays the actual results for the loaded dataset rather than using hardcoded performance values.

### Model interpretability and what-if analysis

Permutation feature importance estimates how much individual variables contribute to predictive performance by measuring changes in error when their values are shuffled.

The what-if simulator independently modifies selected inputs, such as study hours, attendance, tutoring sessions, sleep duration, physical activity and motivation, and compares each new prediction with the original estimate. Numerical changes are capped at observed training ranges. These simulations describe model behavior, not proven causal effects.

## Dataset

The repository includes [`StudentPerformanceFactors (1).csv`](StudentPerformanceFactors%20%281%29.csv), which contains the features used for academic performance analysis.

The regression target is **`Exam_Score`**. The improved model uses 17 input features: 6 numerical and 11 categorical.

| Numerical features | Categorical features |
| :--- | :--- |
| `Hours_Studied` | `Parental_Involvement` |
| `Attendance` | `Access_to_Resources` |
| `Sleep_Hours` | `Extracurricular_Activities` |
| `Previous_Scores` | `Motivation_Level` |
| `Tutoring_Sessions` | `Internet_Access` |
| `Physical_Activity` | `Family_Income` |
| | `Teacher_Quality` |
| | `School_Type` |
| | `Peer_Influence` |
| | `Parental_Education_Level` |
| | `Distance_from_Home` |

`Gender` and `Learning_Disabilities` are excluded from the improved model's inputs. This design decision does not guarantee fairness or eliminate bias from other variables.

The original dataset's source and redistribution license should be verified before public reuse. Synthetic demonstration data generated by `sample_data.py` is intended for demonstration only, not for benchmarking on real student records.

## Getting Started

### Prerequisites

- Python 3.10 or newer (use a version supported by the required dependencies)
- pip
- Internet access for the initial dependency installation
- A web browser

Download or clone this repository using the **Code** button on GitHub, then open a terminal in the project directory.

### Option 1 — Windows quick launch

Double-click `START.bat`, or run the following in PowerShell:

```powershell
.\START.bat
```

The script creates a virtual environment if necessary, installs the dependencies and launches the Streamlit application.

### Option 2 — Manual installation (PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### macOS / Linux

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Open **http://localhost:8501** or the local URL printed by Streamlit. The application runs locally and does not require an API key.

### Usage

1. The application loads the included CSV automatically. You may also upload a compatible dataset from the sidebar or switch to synthetic demo data.
2. Open **Data explorer** to inspect patterns and filter the dataset.
3. Open **Model laboratory** to train and compare the models and inspect their evaluation metrics.
4. Open **Student prediction** to create a student profile and explore what-if scenarios.
5. Use **Batch prediction** to upload multiple profiles and export their estimated exam scores.

## Project Structure

```text
.
├── START.bat                         # Windows startup script
├── StudentDataAnalyser.py            # Original EDA and ML experiment
├── StudentPerformanceFactors (1).csv # Student performance dataset
├── app.py                            # Streamlit dashboard and visualizations
├── model.py                          # Preprocessing, training and prediction
├── requirements.txt                  # Python dependencies
├── sample_data.py                    # Synthetic demo dataset generator
└── README.md                         # Project documentation
```

`StudentDataAnalyser.py` is retained as the original exploratory implementation. The main entry point for the improved application is **`app.py`**.

## Technology Stack

| Technology | Purpose |
| :--- | :--- |
| Python | Application development and machine learning |
| Pandas & NumPy | Data manipulation and numerical computing |
| scikit-learn | Preprocessing, regression, model selection and evaluation |
| Streamlit | Interactive browser-based application |
| Plotly | Interactive charts and data visualization |
| Matplotlib & Seaborn | Visualizations in the original exploratory script |
| Git & GitHub | Version control and project hosting |

## Limitations

This project is an educational research prototype. It assumes independent dataset records, uses fixed model hyperparameters and produces point estimates rather than individual prediction intervals. Real-world predictive performance depends on data quality and representativeness. It should not be used for grading, admissions, placement or other consequential student decisions.

## Future Improvements

- Hyperparameter optimization and more extensive model benchmarking.
- Model persistence and versioning.
- Improved explainability and subgroup performance auditing.
- Automated testing and continuous integration on GitHub.
- Deployment of a public interactive demo using appropriately licensed data.

---

<div align="center">

**Developed by [Patrik Oltean](https://github.com/O-Patrik)**

Machine Learning · Data Analytics · Python Development

</div>
