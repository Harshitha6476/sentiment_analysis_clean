# Sentiment Analysis Project

This is a **Sentiment Analysis web app** built with Python, Streamlit, and machine learning.  
It predicts whether a tweet, review, or comment is **Positive 😃** or **Negative 😞** using **Logistic Regression** and **Random Forest** models with **TF-IDF** feature extraction.

---

## Folder Structure

sentiment_analysis_project/
│
├── app.py
├── notebooks/
│ ├── 01_preprocessing_and_tfidf.ipynb
│ ├── 02_model_training.ipynb
│ └── 03_model_evaluation.ipynb
├── data/
│ ├── raw/reviews.csv
│ └── processed/cleaned_reviews.csv
├── models/
│ ├── logistic_regression.pkl
│ ├── random_forest.pkl
│ └── tfidf_vectorizer.pkl
├── src/
│ ├── init.py
│ └── predict.py
├── requirements.txt
├── README.md
└── .gitignore



---

## How to Run

1. Clone the repository:

```bash
git clone <repo-url>
cd sentiment_analysis_project
pip install -r requirements.txt
streamlit run app.py
