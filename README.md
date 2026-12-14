# Customer Churn Prediction

A machine learning web app that predicts whether a customer is likely to churn (stop using a service), based on their activity, spending, membership and feedback.

Enter a customer's details in the web form and the app returns an instant prediction: **"The customer will churn"** or **"The customer will not churn."**

## Overview

- **Dataset:** about 31,000 customer records with 18 features, each labelled with a churn risk score from 1 (highest risk) to 5 (lowest risk)
- **Goal:** predict the churn risk score, then flag customers with a score below 3 as likely to churn
- **Best model:** Random Forest Classifier
- **App:** a Flask web app that loads the trained model and serves predictions through an HTML form

## How it works

1. **Data cleaning** (`data_refining.py`): loads the raw data (`train.csv`), standardises the text values and encodes the categorical columns (gender, region, membership, offer type, complaint status, feedback and so on) as numbers. It also turns the joining date into years as a member.
2. **Model training** (`MLupdated.ipynb`): scales the features with `StandardScaler`, splits the data into training (95%) and validation (5%) sets, then trains and compares two models.
3. **Web app** (`app.py`): takes the customer's details from the form, scales them the same way as in training and returns the prediction.

## Features used

Age · days since last login · average time spent · average transaction value · points in wallet · gender · region · membership category · years as a member · joined through referral · preferred offer type · medium of operation · internet option · used special discount · offer application preference · past complaint · complaint status · feedback

## Results

Results on the validation set (1,567 customers):

| Model | Accuracy | F1 score (macro) |
|---|---|---|
| **Random Forest** | **74.2%** | **0.62** |
| Support Vector Machine (SVM) | 52.1% | 0.41 |

The Random Forest clearly did better, so it was chosen for predictions.

## Tech stack

- **Language:** Python
- **Data and ML:** pandas, NumPy, scikit-learn
- **Visualisation:** Matplotlib, Seaborn
- **Web app:** Flask, HTML
- **Deployment config:** Gunicorn (`procfile`)

## Project structure

```
Churn_Prediction/
├── app.py                 # Flask web app
├── templates/             # HTML page for the prediction form
├── ML.pkl                 # Saved trained model
├── data_refining.py       # Data cleaning and encoding
├── data_refining.ipynb    # Data cleaning notebook
├── MLupdated.ipynb        # Model training and evaluation
├── train.csv              # Raw training data
├── clean_data.csv         # Cleaned training features
├── score.csv              # Churn risk scores (labels)
├── test_clean_data.csv    # Cleaned test features
├── requirements.txt       # Python dependencies
└── procfile               # Deployment config
```

## Run it locally

```bash
# 1. Clone the repository
git clone https://github.com/manisha-mdr/Churn_Prediction.git
cd Churn_Prediction

# 2. Install the dependencies
pip install -r requirements.txt

# 3. Start the app
python app.py
```

Then open http://127.0.0.1:5000 in your browser, fill in the customer details and click predict.

## Author

**Manisha Manandhar**, Full Stack Engineer
[LinkedIn](https://linkedin.com/in/manishamanandhar) · [GitHub](https://github.com/manisha-mdr)
