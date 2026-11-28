# 🏨 Smart Hotel Booking Cancellation Prediction and Analytics

An end-to-end Machine Learning project that predicts hotel booking cancellations, explores booking patterns, and presents model insights through an interactive Streamlit application.

**Final model:** Tuned Random Forest — **85.22% accuracy** and **78.68% F1-score** on a held-out test set.

## 📌 Project Overview

Hotel booking cancellations can affect revenue, room availability, and operational planning. About 37% of the bookings in this dataset were cancelled, so being able to flag high-risk bookings early is valuable for a hotel.

This project uses historical hotel reservation data to build a classification model that predicts whether a booking is likely to be cancelled. It follows a complete Machine Learning workflow: exploratory data analysis, data cleaning, feature engineering, leakage control, preprocessing, model training, hyperparameter tuning, evaluation, feature importance analysis, and application development.

## 🎯 Problem Statement

Predict whether a hotel booking will be cancelled using reservation information that is available at booking time, and identify which features contribute most to the model's predictions.

This is a **binary classification** problem (`is_canceled`: 1 = cancelled, 0 = not cancelled).

## 📊 Dataset

- **Dataset:** Hotel Booking Demand
- **Source:** [Kaggle – Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)
- **Original records:** 119,390
- **Original columns:** 32
- **Target variable:** `is_canceled`
- **Cleaned dataset:** 119,208 records and 33 columns
- **Class balance:** about 63% not cancelled and 37% cancelled (moderately imbalanced)

The cleaned dataset was produced after removing invalid records and performing data cleaning and feature engineering.

To reproduce the analysis, download the dataset from Kaggle and place the original CSV file in the `data/` directory as `hotel_bookings.csv`.

## 🛠️ Technologies Used

- **Language:** Python
- **Data manipulation:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Web application:** Streamlit
- **Model serialization:** Joblib
- **Development:** Jupyter Notebook, VS Code
- **Version control:** Git and GitHub
- **Deployment:** AWS EC2

## 🔄 Project Workflow

1. **Exploratory Data Analysis:** Examined booking patterns, cancellation trends, and feature distributions.
2. **Data Cleaning:** Removed 180 bookings with zero guests and 2 invalid ADR records (one negative, one extreme), handled missing values, and prepared the dataset for modelling.
3. **Feature Engineering:** Created `total_guests`, `has_agent`, and `has_company`, and dropped the high-cardinality `agent` and `company` ID columns.
4. **Feature Selection:** Removed five columns that would cause target leakage, leaving 27 input features.
5. **Data Splitting:** Used a group-aware 80/20 train/test split so identical bookings never appear in both sets.
6. **Preprocessing:** Applied One-Hot Encoding to categorical features and Standard Scaling to numerical features using a Scikit-learn `ColumnTransformer` (27 features become 103 columns).
7. **Model Training:** Compared Logistic Regression, Decision Tree, and Random Forest using group-aware cross-validation.
8. **Hyperparameter Tuning:** Tuned the Decision Tree (GridSearchCV) and the Random Forest (RandomizedSearchCV).
9. **Model Evaluation:** Evaluated the final model once on the held-out test set.
10. **Feature Importance:** Examined the most influential features in the tuned Random Forest.
11. **Streamlit Application:** Built an interactive interface for cancellation prediction and model insights.
12. **Deployment:** Deployed the application on an AWS EC2 instance for demonstration.

## 🔎 Key Findings from EDA

| Feature | Finding |
| --- | --- |
| Hotel type | City Hotel 41.73% cancelled vs Resort Hotel 27.76% |
| Lead time | Cancelled bookings averaged about 145 days vs about 80 days for non-cancelled |
| Deposit type | Non Refund 99.36% cancelled vs No Deposit 28.38% |
| Customer type | Transient 40.75% cancelled vs Group 10.23% |
| Special requests | Bookings with no special requests had the highest cancellation rate (47.72%) |

The high cancellation rate for non-refundable bookings was unexpected. It is treated as an association, not a cause, and the feature was kept only after confirming it is known at booking time.

## 🛡️ Data Leakage and Duplicate Handling

- **Leakage columns removed:** `reservation_status`, `reservation_status_date`, `assigned_room_type`, `booking_changes`, and `days_in_waiting_list`, because they reveal the outcome or are only known after booking.
- **Duplicates kept, not deleted:** The data has no booking ID, so identical-looking rows may be genuine separate bookings. Of 84,845 unique feature combinations, 304 contained both outcomes.
- **Group-aware evaluation:** Identical rows were given the same group ID. `GroupShuffleSplit` was used for the train/test split (verified: zero shared groups), and `StratifiedGroupKFold` was used for cross-validation and tuning.
- **No preprocessing leakage:** Encoders and scalers are fitted on training data only, and refitted inside each cross-validation fold through a `Pipeline`.
- **Test set used once:** All model comparison and tuning used training data only.

## 🤖 Model Comparison

F1-scores for the cancellation class, from 3-fold group-aware cross-validation on the training data:

| Model | Untuned CV F1 | Tuned CV F1 |
| --- | --- | --- |
| Logistic Regression | 0.7132 | Not tuned |
| Decision Tree | 0.7691 | 0.7695 |
| Random Forest | 0.7591 | **0.7792** |

The tuned Random Forest achieved the best cross-validation F1-score and was selected as the final model.

- **Decision Tree:** `GridSearchCV` over 12 combinations. Best settings: `max_depth=10`, `min_samples_split=2`, `min_samples_leaf=5`.
- **Random Forest:** `RandomizedSearchCV` with 8 sampled combinations. Best settings: `n_estimators=100`, `max_depth=20`, `min_samples_split=2`, `min_samples_leaf=1`.

F1 was used as the selection metric because accuracy alone was misleading: the untuned Random Forest had the best accuracy, but the Decision Tree had better recall for cancellations.

## 📈 Final Model Performance

**Tuned Random Forest Classifier — held-out test set (24,221 bookings)**

| Metric | Score |
| --- | --- |
| Accuracy | 85.22% |
| Precision | 85.56% |
| Recall | 72.82% |
| F1-score | 78.68% |

The confusion matrix was:

| | Predicted Not Cancelled | Predicted Cancelled |
| --- | --- | --- |
| Actual Not Cancelled | 14,032 | 1,115 |
| Actual Cancelled | 2,466 | 6,608 |

<p align="center">
  <img src="images/confusion_matrix.png" alt="Tuned Random Forest confusion matrix" width="460">
</p>

The cross-validation F1 (77.92%) is close to the test F1 (78.68%), which suggests the model generalises well. The model is conservative: when it flags a booking as cancelled it is usually right (precision 85.56%), but it misses about 27% of real cancellations (recall 72.82%).

## 🔍 Feature Importance

The top five grouped feature-importance scores from the tuned Random Forest were:

| Feature | Importance |
| --- | --- |
| Deposit Type | 21.54% |
| Country | 13.42% |
| Lead Time | 10.03% |
| Market Segment | 8.33% |
| Total Special Requests | 6.64% |

<p align="center">
  <img src="images/feature_importance_grouped.png" alt="Top 10 original features by importance" width="620">
</p>

One-hot encoded columns were summed back to their original feature. These scores describe how much the model uses each feature; they do not establish that a feature causes cancellations.

## ⚠️ Limitations and Future Work

**Limitations**

- Recall is 72.82%, so about 27% of actual cancellations are missed.
- Feature importance is impurity-based, so it shows what the model uses, not the direction or cause of an effect.
- The train/test split is group-aware but random, not time-based.
- Random Forest tuning tested 8 of 24 possible combinations, and the best values (`max_depth=20`, `min_samples_leaf=1`) sit at the edges of the search grid.
- The group-aware split addresses duplicate-related leakage but cannot remove every possible source of leakage.

**Future work**

- Improve recall with threshold tuning or class weights.
- Widen the hyperparameter search and try gradient boosting models such as XGBoost or LightGBM.
- Add features such as total nights, season, and arrival month, and use agent and company IDs more fully.
- Use a time-based split to better mimic real-world prediction on future bookings.
- Explore SHAP or permutation importance for richer explanations.

## 🖥️ Streamlit Application

The application contains four sections:

- **Home:** Project introduction and overview.
- **Prediction:** Accepts booking details and displays the predicted cancellation outcome and cancellation probability.
- **Model Performance:** Presents the model evaluation metrics.
- **Feature Insights:** Displays the most important features used by the model.

The prediction page asks the user for five inputs: hotel type, lead time, deposit type, total special requests, and average daily rate (ADR). The application uses saved default values for the remaining model features.

<p align="center">
  <img src="images/streamlit_home.png" alt="Streamlit app home page" width="700">
</p>

<p align="center">
  <img src="images/streamlit_prediction.png" alt="Streamlit app prediction page" width="700">
</p>

## 📁 Repository Structure

```
Hotel_Booking_ML_Project/
├── data/
│   └── hotel_bookings_cleaned.csv
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_feature_selection.ipynb
│   ├── 04_preprocessing.ipynb
│   ├── 05_model_training.ipynb
│   ├── 06_hyperparameter_tuning.ipynb
│   └── 07_model_explainability.ipynb
├── src/
├── models/
│   ├── tuned_random_forest.pkl
│   ├── preprocessor.pkl
│   └── input_defaults.json
├── images/
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

The original and cleaned CSV files are not necessarily included in the public repository. Download the original dataset from Kaggle when reproducing the notebooks.

## 📓 Notebooks

Run the notebooks in order:

| Notebook | Purpose |
| --- | --- |
| `01_eda.ipynb` | Explore the data and cancellation patterns |
| `02_data_cleaning.ipynb` | Handle missing values, invalid records, and create new features |
| `03_feature_selection.ipynb` | Remove leakage columns and create the group-aware train/test split |
| `04_preprocessing.ipynb` | Build and save the preprocessing pipeline |
| `05_model_training.ipynb` | Train and compare the three baseline models |
| `06_hyperparameter_tuning.ipynb` | Tune the models and evaluate the final model on the test set |
| `07_model_explainability.ipynb` | Analyse feature importance |

## ⚙️ Run the Application Locally

### 1. Clone the repository

```
git clone https://github.com/Hamnamohdraffi/Hotel_Booking_ML_Project.git
cd Hotel_Booking_ML_Project
```

### 2. Create a virtual environment

```
python -m venv .venv
```

### 3. Activate the environment

**Windows:**

```
.venv\Scripts\activate
```

**macOS / Linux:**

```
source .venv/bin/activate
```

### 4. Install dependencies

```
pip install -r requirements.txt
```

### 5. Run Streamlit

```
streamlit run app.py
```

The application will usually be available at [http://localhost:8501](http://localhost:8501).

**Note:** The trained model file `models/tuned_random_forest.pkl` and `models/input_defaults.json` must be present to run the prediction application. The original dataset is needed to reproduce the analysis and training workflow, but not for normal app prediction.

## 🚀 Project Status

**Completed** — The project includes data exploration, cleaning, leakage-aware preprocessing, model development and evaluation, feature importance analysis, a Streamlit application, and an AWS EC2 deployment for demonstration.

## 👩‍💻 Author

**Hamna Mohammed Raffi**

B.Tech Computer Science and Engineering Graduate

[GitHub Profile](https://github.com/Hamnamohdraffi)

---

*Developed as a hands-on Machine Learning project to apply data science concepts to a hotel booking cancellation prediction problem.*
