# 🏨 Smart Hotel Booking Cancellation Prediction and Analytics

An end-to-end Machine Learning project that predicts hotel booking cancellations, explores booking patterns, and presents model insights through an interactive Streamlit application.

## 📌 Project Overview

Hotel booking cancellations can affect revenue, room availability, and operational planning. This project uses historical hotel reservation data to build a classification model that predicts whether a booking is likely to be cancelled.

The project follows a complete Machine Learning workflow, including exploratory data analysis, data cleaning, feature engineering, preprocessing, model training, hyperparameter tuning, evaluation, feature importance analysis, and application development.

## 🎯 Problem Statement

The objective is to predict hotel booking cancellations using reservation-related information and explore which features contribute most to the model's predictions.

## 📊 Dataset

- **Dataset:** Hotel Booking Demand
- **Source:** [Kaggle – Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)
- **Original records:** 119,390
- **Original columns:** 32
- **Target variable:** `is_canceled`
- **Cleaned dataset:** 119,208 records and 33 columns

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
2. **Data Cleaning:** Handled missing values, removed invalid guest records and an extreme ADR outlier, and prepared the dataset for modelling.
3. **Feature Engineering:** Created features such as total guests, whether an agent was present, and whether a company was present.
4. **Feature Selection:** Removed columns that could cause target leakage, including reservation outcome information.
5. **Data Splitting:** Used a group-aware train/test split to reduce leakage from identical feature combinations.
6. **Preprocessing:** Applied One-Hot Encoding to categorical features and Standard Scaling to numerical features using a Scikit-learn ColumnTransformer.
7. **Model Training:** Compared Logistic Regression, Decision Tree, and Random Forest classifiers using group-aware cross-validation.
8. **Hyperparameter Tuning:** Tuned Decision Tree and Random Forest models.
9. **Model Evaluation:** Evaluated the final model on a held-out test set.
10. **Feature Importance:** Examined the most influential features in the tuned Random Forest model.
11. **Streamlit Application:** Built an interactive interface for cancellation prediction and model insights.
12. **Deployment:** Deployed the application on an AWS EC2 instance for demonstration.

## 🤖 Model Comparison

The following F1-scores were obtained for the cancellation class during group-aware cross-validation:

| Model | Cross-validation F1-score |
|---|---:|
| Logistic Regression | 0.7132 |
| Decision Tree | 0.7691 |
| Random Forest | 0.7591 |

The Random Forest model was selected for hyperparameter tuning. Its best cross-validation F1-score after tuning was **0.7792**.

## 📈 Final Model Performance

**Tuned Random Forest Classifier — held-out test set**

| Metric | Score |
|---|---:|
| Accuracy | 85.22% |
| Precision | 85.56% |
| Recall | 72.82% |
| F1-score | 78.68% |

The confusion matrix was:

| | Predicted Not Cancelled | Predicted Cancelled |
|---|---:|---:|
| Actual Not Cancelled | 14,032 | 1,115 |
| Actual Cancelled | 2,466 | 6,608 |

## 🔍 Feature Importance

The top five grouped feature-importance scores from the tuned Random Forest model were:

| Feature | Importance |
|---|---:|
| Deposit Type | 21.54% |
| Country | 13.42% |
| Lead Time | 10.03% |
| Market Segment | 8.33% |
| Total Special Requests | 6.64% |

These scores describe the model's feature importance; they do not establish that a feature causes cancellations.

## 🖥️ Streamlit Application

The application contains four sections:

- **Home:** Project introduction and overview.
- **Prediction:** Accepts booking details and displays the predicted cancellation outcome and cancellation probability.
- **Model Performance:** Presents the model evaluation metrics.
- **Feature Insights:** Displays the most important features used by the model.

The prediction page asks the user for five inputs: hotel type, lead time, deposit type, total special requests, and average daily rate (ADR). The application uses saved default values for the remaining model features.

## 📁 Repository Structure

```text
Hotel_Booking_ML_Project/
├── data/
│   └── hotel_bookings_cleaned.csv
├── notebooks/
│   └── Jupyter notebooks for EDA, cleaning, preprocessing,
│       model training, tuning, and feature analysis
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

## ⚙️ Run the Application Locally

### 1. Clone the repository

```bash
git clone https://github.com/Hamnamohdraffi/Hotel_Booking_ML_Project.git
cd Hotel_Booking_ML_Project
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

**Windows:**

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run Streamlit

```bash
streamlit run app.py
```

The application will usually be available at [http://localhost:8501](http://localhost:8501).

**Note:** The trained model file `models/tuned_random_forest.pkl` and `models/input_defaults.json` must be present to run the prediction application. The original dataset is needed to reproduce the analysis and training workflow, but not for normal app prediction.

## 🚀 Project Status

**Completed** — The project includes data exploration, cleaning, preprocessing, model development and evaluation, feature importance analysis, a Streamlit application, and an AWS EC2 deployment for demonstration.

## 👩‍💻 Author

**Hamna Mohammed Raffi**

B.Tech Computer Science and Engineering Graduate

[GitHub Profile](https://github.com/Hamnamohdraffi)

---

*Developed as a hands-on Machine Learning project to apply data science concepts to a hotel booking cancellation prediction problem.*
