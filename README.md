# 🚢 Titanic Survival Prediction

A machine learning classification project built to predict passenger survival on the RMS Titanic using exploratory data analysis (EDA), domain-driven feature engineering, and hyperparameter-tuned models.

---

## 📌 Project Overview

The goal of this project is to determine whether passenger survival can be accurately predicted based on demographic and ticket features (such as sex, age, passenger class, fare, and family size). 

Three classification algorithms were trained, evaluated via 5-fold stratified cross-validation, and compared on a held-out test set:
* **K-Nearest Neighbors (KNN)**
* **Decision Tree Classifier**
* **Gaussian Naive Bayes**

---

## 📂 Repository Structure

```text
├── Titanic_Survival_Prediction.ipynb   # Main Jupyter Notebook with full EDA, preprocessing, and modeling
├── train.csv                           # Training dataset (891 passengers)
├── test.csv                            # Kaggle competition test dataset
├── gender_submission.csv               # Sample submission file
└── README.md                           # Project documentation
```

---

## 🛠️ Methodology & Workflow

1. **Exploratory Data Analysis (EDA):**
   * Analyzed survival rates across sex, passenger class (`Pclass`), age groups, and fare distributions.
   * Evaluated feature correlations and identified right-skewness in ticket fares.
2. **Feature Engineering:**
   * **`Title`**: Extracted social titles (`Mr`, `Mrs`, `Miss`, `Master`, `Rare`) from passenger names using regular expressions.
   * **`FamilySize` & `IsAlone`**: Combined `SibSp` and `Parch` to capture family group dynamics.
   * **`HasCabin`**: Converted the sparsely populated `Cabin` column (~77% missing) into a binary indicator.
3. **Data Preprocessing:**
   * Performed an 80/20 stratified train-test split (`random_state=42`).
   * Imputed missing `Age` values using the median age grouped by `Title`, and filled missing `Embarked` values with the mode.
   * Applied a `log(1 + x)` transformation to `Fare` to reduce skewness and outlier impact.
   * Encoded categorical features (`Sex` as binary; `Embarked` and `Title` via One-Hot Encoding) and standardized numerical features using `StandardScaler`.
4. **Model Selection & Tuning:**
   * Tuned hyperparameters for KNN, Decision Tree, and Gaussian Naive Bayes using `GridSearchCV` with 5-fold `StratifiedKFold`.
   * Applied a parsimony tie-breaker rule before evaluating on the test set, selecting the **Decision Tree** as the final model.

---

## 📊 Key Results

Evaluated on the held-out test split (**179 passengers**):

| Metric | Final Model (Decision Tree) |
| :--- | :---: |
| **Accuracy** | **83.2%** |
| **Precision** | **82.0%** |
| **Recall** | **72.5%** |
| **F1-Score** | **0.769** |
| **AUC-ROC** | **0.853** |

* **Baseline Comparison:** Always predicting *"Did not survive"* yields **61.5%** accuracy—meaning the Decision Tree improves accuracy by **+21.7 percentage points**.
* **Most Important Features:** Passenger **Title** (capturing both sex and age distinctions, such as adult men vs. young boys), **Ticket Class (`Pclass`)**, and **Family Size**.

---

## ⚠️ Limitations

* **Small Sample Size:** The training dataset contains only 891 records.
* **Missing Data:** `Cabin` information is missing for ~77% of passengers, and `Age` had to be imputed for ~20% of records.
* **Historical Bias:** The patterns learned reflect the specific social norms and evacuation protocols of 1912 (*"women and children first"*) and do not generalize to modern maritime disasters.

---

## 🚀 How to Run

1. Clone this repository:
   ```bash
   git clone (https://github.com/ahmadsahalscholar-hub/Titanic-Survival-Prediction)
   cd <Titanic-Survival-Prediction>
   ```
2. Install the required libraries:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn
   ```
3. Open and run `Titanic_Survival_Prediction.ipynb` in Jupyter Notebook, VS Code, or Google Colab.
