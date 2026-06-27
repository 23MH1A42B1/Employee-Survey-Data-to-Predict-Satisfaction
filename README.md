# Employee Survey Analysis: Predict Satisfaction & Extract Insights

This project builds an end-to-end analytical pipeline to process, analyze, and predict employee satisfaction using quantitative and qualitative survey data. Combining demographic information, 1-5 Likert scale ratings, and unstructured open comments, the system performs statistical hypothesis testing, text preprocessing, sentiment analysis, and random forest classification. It presents these insights through an interactive Streamlit dashboard and a detailed HR executive report.

---

## System Architecture

```mermaid
graph TD
    Raw_Demographics[demographics.csv] --> Merge[Data Cleaning & Merging]
    Raw_Survey[survey_responses.csv] --> Merge
    Merge --> Calc[Calculate Composite Scores]
    Calc --> NLP[NLP Preprocessing & Sentiment Score]
    NLP --> TFIDF[TF-IDF Vectorization]
    
    TFIDF --> Clean_CSV[clean_survey_data.csv]
    
    Clean_CSV --> EDA[Exploratory Data Analysis]
    Clean_CSV --> Stats[Hypothesis Testing]
    Stats --> Stats_JSON[statistical_results.json]
    
    Clean_CSV --> Split[Train/Test Split]
    Split --> Train[Train Random Forest Classifier]
    Train --> Eval[Evaluate Performance]
    Eval --> Eval_JSON[evaluation_metrics.json]
    Train --> Feat_Imp[Extract Feature Importances]
    Feat_Imp --> Feat_JSON[feature_importance.json]
    Train --> Serialize[Serialize Model]
    Serialize --> Model_PKL[satisfaction_model.pkl]
    
    Clean_CSV --> Dashboard[Streamlit Dashboard]
    Feat_JSON --> Dashboard
```

---

## Directory Structure

The project has the following modular structure:

```text
employee-survey-analysis/
├── data/
│   ├── raw/                 # Original generated CSVs (demographics, survey)
│   └── processed/           # Processed and enriched clean_survey_data.csv
├── notebooks/
│   └── 01_exploratory_data_analysis.ipynb  # EDA & Hypothesis testing notebook
├── src/
│   ├── __init__.py          # Source package initializer
│   ├── data_generator.py    # Script to create synthetic data
│   ├── data_cleaning.py     # Pandas merging & imputation pipeline
│   ├── nlp_processing.py    # Text analytics, VADER sentiment & TF-IDF extraction
│   ├── statistical_analysis.py # Statistical testing script (Kruskal-Wallis)
│   └── model_training.py    # Random Forest classifier training wrapper
├── dashboard.py             # Streamlit application
├── requirements.txt         # Dependency pinning (Python 3.14 compatible)
├── README.md                # Project documentation (this file)
└── hr_recommendations.md    # Final executive summary & recommendation report
```

---

## Environment Setup & Installation

Follow these steps to establish a clean environment and run this project:

### 1. Initialize Virtual Environment
Initialize a Python virtual environment to isolate the project packages:
```bash
# On Windows
python -m venv venv
venv\Scripts\activate

# On macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies
Install all required libraries pinned in `requirements.txt`:
```bash
pip install -r requirements.txt
```

---

## Running the Data Pipeline

To process the survey data end-to-end, execute the following scripts in order:

### Step 1: Generate Mock Data
Simulate realistic employee demographic and survey response CSVs:
```bash
python src/data_generator.py
```
*Outputs: `data/raw/demographics.csv` and `data/raw/survey_responses.csv`.*

### Step 2: Clean and Merge Data
Combine demographic and survey data, impute missing values, and calculate composite scores:
```bash
python src/data_cleaning.py
```

### Step 3: Run NLP Processing
Perform VADER sentiment analysis and TF-IDF feature extraction on comments:
```bash
python src/nlp_processing.py
```
*Outputs: `data/processed/clean_survey_data.csv` (fully enriched dataset).*

### Step 4: Perform Statistical Hypothesis Testing
Execute Kruskal-Wallis H-test comparing satisfaction levels across departments:
```bash
python src/statistical_analysis.py
```
*Outputs: `statistical_results.json`.*

### Step 5: Train and Evaluate Predictive Model
Split the data, train a RandomForestClassifier, evaluate F1 and accuracy metrics, and extract feature importances:
```bash
python src/model_training.py
```
*Outputs: `satisfaction_model.pkl`, `evaluation_metrics.json`, and `feature_importance.json`.*

---

## Interactive Dashboard

Launch the interactive Streamlit dashboard to explore overall satisfaction, sentiment distributions, and predictor importances:

```bash
streamlit run dashboard.py
```

*The application will automatically load in your default browser at `http://localhost:8501`.*

---

## Output Artifacts & JSON Schemas

The pipeline generates the following files at the root of the project:

### `statistical_results.json`
Stores the results of the Kruskal-Wallis test:
```json
{
    "test_name": "Kruskal-Wallis H-test",
    "statistic": 70.65825700877995,
    "p_value": 1.6481977797746764e-14
}
```

### `evaluation_metrics.json`
Stores performance metrics of the Random Forest model on the test split:
```json
{
    "accuracy": 0.91,
    "f1_score": 0.9029965319808381
}
```

### `feature_importance.json`
Maps all features (numerical scores, demographics, and TF-IDF tokens) to their relative predictive weights:
```json
{
    "sentiment_score": 0.22538360488722375,
    "composite_engagement_score": 0.140595810654719,
    "tenure_years": 0.06806842860444852,
    "q_work_life_balance": 0.04517064542161933,
    "tfidf_better": 0.041722058029624344,
    "q_manager_effectiveness": 0.03858540079859486,
    ...
}
```
