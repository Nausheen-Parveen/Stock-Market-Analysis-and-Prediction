# Stock Market Analysis and Prediction

## 📌 Project Overview

This project focuses on analyzing historical stock market data using data science and machine learning techniques. It covers the complete workflow from dataset collection and data quality assessment to preprocessing, feature engineering, exploratory data analysis, visualization, and predictive modeling.

The project also includes an interactive **Streamlit dashboard** for presenting important insights and data quality information in an easy-to-understand format.

## 🎯 Objectives

- Collect and prepare historical stock market data for analysis.
- Assess the quality of the dataset by checking missing values, duplicates, and data consistency.
- Clean and preprocess the data before analysis.
- Engineer useful features from historical stock information.
- Perform Exploratory Data Analysis (EDA) to understand stock price and trading patterns.
- Apply machine learning models to predict next-session stock price movement.
- Present important insights through an interactive dashboard.

## 📊 Dataset

The dataset contains historical stock market information with features such as:

- Date
- Stock
- Open Price
- High Price
- Low Price
- Close Price
- Trading Volume

The raw dataset was checked for missing values, duplicate records, data types, and other data-quality issues before further processing.

## 🧹 Data Preprocessing

The preprocessing stage included:

- Converting dates into the appropriate datetime format.
- Converting price and volume columns into numeric data types.
- Checking and removing duplicate records.
- Handling missing or unusable values.
- Validating OHLC (Open, High, Low, Close) prices and trading volume.
- Sorting observations by stock and date to maintain chronological order.

## ⚙️ Feature Engineering

Additional features were generated from the historical stock data to improve analysis and machine learning.

These included features based on:

- Previous returns
- Moving averages
- Rolling volatility
- Historical price behaviour
- Next-session closing price

Because some engineered features depend on previous observations, a small number of rows naturally become unavailable during feature engineering.

## 📈 Exploratory Data Analysis

Exploratory Data Analysis was performed to understand:

- Stock price behaviour
- Return distributions
- Trading activity
- Short-term market trends
- Relationships between engineered features
- Patterns and variations across stocks

Visualizations were used to make these patterns easier to interpret.

## 🤖 Machine Learning Models

Three machine learning algorithms were explored in this project:

### Logistic Regression
Used as a classification model to estimate the probability of stock price movement based on the selected features.

### K-Nearest Neighbors (KNN)
Makes predictions based on the behaviour of the most similar observations in the dataset.

### Decision Tree
Uses a tree-based structure of decision rules to classify observations based on different feature values.

## 🖥️ Interactive Dashboard

A **Streamlit dashboard** was developed to provide an interactive view of the dataset and analysis.

The dashboard includes information related to:

- Dataset overview
- Data quality
- Missing values and duplicate analysis
- Stock market visualizations
- Important analytical insights

## 🛠️ Technologies Used

- **Python**
- **Pandas**
- **NumPy**
- **Matplotlib**
- **Seaborn**
- **Scikit-learn**
- **Streamlit**
- **Jupyter Notebook**

## 📂 Project Structure

```text
Stock-Market-Analysis-and-Prediction/
│
├── README.md
├── data/
│   └── Stock Market Dataset
│
├── notebooks/
│   └── Data Analysis and Machine Learning
│
├── app/
│   └── Streamlit Dashboard
│
├── screenshots/
│   └── Dashboard and Visualization Images
│
└── report/
    └── Project Report
```

## 🔄 Project Workflow

**Dataset Collection → Data Quality Assessment → Data Cleaning → Data Preprocessing → Feature Engineering → Exploratory Data Analysis → Machine Learning → Visualization → Streamlit Dashboard**

## 👩‍💻 My Contributions

My primary contributions to this project included:

- Dataset collection and selection
- Dataset loading and integration
- Data quality assessment
- Missing value analysis
- Duplicate detection
- Data cleaning and preprocessing
- Data validation
- Data quality dashboard development
- Supporting the overall data science workflow and project implementation

## 🚀 Future Improvements

The project can be further improved by:

- Adding more stocks and longer historical periods.
- Experimenting with additional machine learning models.
- Performing advanced hyperparameter tuning.
- Adding more technical indicators.
- Improving the prediction pipeline.
- Expanding the Streamlit dashboard with additional interactive features.

## 👩‍🎓 Author

**Nausheen Parveen**  
B.Tech Computer Science Engineering – Data Science  
UPES

GitHub: **Nausheen-Parveen**
