# Credit Card Fraud Detection

**End-to-End Data Science Project | Kaggle Playground Series S6E11**

An end-to-end machine learning project focused on credit card fraud detection, combining data ingestion, ETL pipelines, relational database management, statistical analysis, feature engineering, predictive modeling, and experiment tracking.

The project uses the [Kaggle Playground Series S6E11 – Predicting Credit Card Fraud](https://www.kaggle.com/competitions/playground-series-s6e11) dataset to investigate fraudulent transaction patterns and develop machine learning models capable of estimating fraud probabilities.

---

## 1. Project Overview

Credit card fraud detection is a challenging binary classification problem characterized by highly imbalanced data, complex relationships between transaction attributes, and the need to identify potentially fraudulent behavior.

This project develops a structured analytical and modeling workflow, starting from raw transaction data and progressing through data validation, database integration, exploratory analysis, feature engineering, model development, and prediction generation.

Rather than focusing exclusively on predictive performance, the project emphasizes the entire data lifecycle, including data quality, statistical reasoning, reproducibility, and systematic experimentation.

The implementation integrates Python-based data processing, PostgreSQL for relational data management, SQL for analytical queries, Metabase for interactive data exploration, and MLflow for experiment tracking.

## 2. Problem Statement

The objective is to estimate the probability that a credit card transaction is fraudulent.

The target variable is:

- `is_fraud = 0`: Legitimate transaction.
- `is_fraud = 1`: Fraudulent transaction.

The competition provides a synthetically generated dataset inspired by a real-world credit card fraud detection dataset.

The classification problem presents a significant class imbalance, with fraudulent transactions representing approximately 1.67% of the training observations.

The official evaluation metric is **Area Under the Receiver Operating Characteristic Curve (ROC-AUC)**.

Because the evaluation focuses on predicted probabilities rather than fixed classification labels, the modeling process prioritizes the ability to distinguish fraudulent transactions from legitimate ones across different decision thresholds.

## 3. Dataset Description

The project uses three datasets provided by Kaggle.

| Dataset | Records | Description |
|---|---:|---|
| `train.csv` | 699,960 | Transaction features and fraud labels. |
| `test.csv` | 299,984 | Transaction features without fraud labels. |
| `sample_submission.csv` | 299,984 | Submission template. |

### Dataset characteristics

| Characteristic | Value |
|---|---:|
| Training observations | 699,960 |
| Test observations | 299,984 |
| Original predictive features | 24 |
| Numerical features | 13 |
| Categorical features | 5 |
| Boolean features | 6 |
| Fraudulent transactions | 11,689 |
| Fraud prevalence | 1.67% |

Initial data validation confirmed:

- No missing values in the original datasets.
- No duplicate records.
- No duplicated transaction identifiers.
- No overlapping identifiers between training and test datasets.
- Consistent predictor structures and data types across both datasets.
- Valid binary values in the target variable.

The `id` column is treated as an identifier rather than a predictive feature.

## 4. Data Engineering & Database Architecture

The project implements a data ingestion and ETL workflow to move the original competition datasets into a structured PostgreSQL database.

### ETL Pipeline

The ETL process is organized into three main stages:

**Extraction**
- Access and load the original Kaggle datasets.
- Validate the availability and structure of input files.
- Inspect column names and data types.

**Transformation**
- Perform structural and data quality validations.
- Check missing values and duplicated records.
- Validate identifiers and target values.
- Prepare datasets for relational storage.

**Loading**
- Load the transformed datasets into PostgreSQL.
- Organize the data using a relational schema.
- Make the resulting tables available for SQL-based analysis.

### Database Management

PostgreSQL serves as the central data storage layer.

The database includes structured tables for:

- Training transactions.
- Test transactions.
- Sample submission records.

SQL scripts are used to define the database schema and perform analytical operations.

The database layer separates raw data management from downstream analytical and modeling workflows.

### SQL Analysis

SQL is used to perform exploratory and validation queries directly against the database.

Analytical operations include:

- Dataset profiling and record counts.
- Target distribution analysis.
- Fraud prevalence calculations.
- Aggregations by categorical variables.
- Fraud rate analysis across transaction attributes.
- Group-level comparisons and statistical summaries.

**Technologies:** Python, PostgreSQL, SQL.

## 5. Exploratory Data Analysis (EDA)

The exploratory analysis investigates the statistical characteristics of the dataset, the distribution of fraudulent transactions, and potential relationships between transaction attributes and fraud occurrence.

The analysis combines Python-based statistical exploration with SQL queries and interactive visualization through Metabase.

### 5.1 Target Distribution and Class Imbalance

The training dataset exhibits substantial class imbalance.

| Transaction Class | Records | Percentage |
|---|---:|---:|
| Legitimate | 688,271 | 98.33% |
| Fraudulent | 11,689 | 1.67% |

This imbalance makes accuracy insufficient as a standalone evaluation metric.

ROC-AUC is therefore used as the primary metric, with Average Precision providing complementary information about performance on the minority class.

### 5.2 Numerical Feature Analysis

The numerical analysis investigates:

- Distribution shapes and statistical moments.
- Mean, median, variance, and standard deviation.
- Skewness and excess kurtosis.
- Percentiles and extreme values.
- Differences between fraudulent and legitimate transactions.
- Potential nonlinear relationships.

Particular attention was given to transaction amounts, account balances, merchant risk scores, transaction velocity, and time-related variables.

For example, the analysis identified pronounced right-skewness in monetary variables:

| Feature | Original Skewness | Skewness after `log1p` |
|---|---:|---:|
| `account_balance_usd` | 14.44 | 0.65 |
| `amount_usd` | 7.00 | 1.45 |

These findings helped identify potential transformations for subsequent feature engineering experiments.

### 5.3 Categorical and Boolean Analysis

Categorical and binary variables were investigated through frequency distributions and fraud rates.

The analysis examined attributes such as:

- Authentication methods.
- Merchant categories.
- Transaction channels.
- Card types.
- Device types.
- Foreign transaction indicators.
- VPN usage.
- IP country mismatches.

The objective was to identify meaningful differences in fraud prevalence across transaction characteristics and potential interactions between variables.

### 5.4 Interactive Data Visualization

Metabase was integrated with PostgreSQL to explore the transaction data through interactive dashboards.

This provided an additional analytical layer for examining:

- Target distribution.
- Fraud prevalence.
- Categorical breakdowns.
- Numerical distributions.
- Transaction characteristics.
- Potential fraud patterns.

**Technologies:** Python, Pandas, NumPy, Matplotlib, Seaborn, SQL, PostgreSQL, Metabase.

## 6. Distribution Analysis & Dataset Shift

A dedicated analysis was conducted to investigate the statistical distributions of the dataset and assess potential differences between training and test observations.

### 6.1 Distribution Analysis

The numerical distributions were examined using:

- Descriptive statistics.
- Histograms and distribution plots.
- Percentile analysis.
- Skewness and excess kurtosis.
- Logarithmic transformations.
- Normality assessment.

Particular attention was given to variables with pronounced asymmetry and long-tailed distributions.

The analysis showed that `log1p` substantially improves the distributional shape of monetary variables, especially `account_balance_usd`.

It also identified a mixed distribution in `velocity_score`, characterized by a point mass at zero and a continuous distribution over positive values.

### 6.2 Train/Test Distribution Shift

A comparative analysis was performed to investigate potential covariate shift between training and test datasets.

The following statistical methods were applied:

| Method | Purpose |
|---|---|
| Kolmogorov-Smirnov (KS) | Compare numerical distributions. |
| Standardized Mean Difference (SMD) | Measure differences in standardized means. |
| Population Stability Index (PSI) | Quantify distributional stability. |
| Chi-square test | Compare categorical proportions. |
| Cramér's V | Measure categorical effect sizes. |

The results indicated very small differences between the marginal distributions of training and test predictors.

For numerical variables:

- KS statistics ranged approximately from 0.00008 to 0.00383.
- SMD values were close to zero.
- PSI values were approximately between 0.00000 and 0.00009.

Although some categorical comparisons produced statistically significant p-values, their corresponding effect sizes were negligible.

**Conclusion:** No evidence of practically relevant marginal covariate shift was identified in the examined features.

This supported the decision to retain the original training and test distributions without applying additional distribution correction techniques at this stage.

## 7. Feature Engineering

Feature engineering was approached as a hypothesis-driven process based on the exploratory findings.

Rather than applying transformations indiscriminately, candidate features were identified through statistical analysis and evaluated experimentally against the original feature representation.

### 7.1 Transformation Candidates

The investigation identified several potentially useful transformations:

| Feature | Candidate Transformation |
|---|---|
| `amount_usd` | Logarithmic transformation. |
| `account_balance_usd` | Logarithmic transformation. |
| `merchant_risk_score` | Nonlinear representation using bins or splines. |
| `velocity_score` | Zero-value indicator and original score. |
| `txn_count_last_24h` | Numerical, categorical, and grouped representations. |
| `hours_since_last_txn` | Logarithmic transformation or short-interval indicator. |
| `cvv_retry_count` | Categorical representation and retry-count indicators. |

### 7.2 Interaction Features

The exploratory analysis also identified potentially informative interactions:

- `is_foreign_transaction × ip_country_mismatch`
- `used_vpn × ip_country_mismatch`

These combinations exhibited substantially higher fraud rates than their corresponding marginal groups.

For example:

| Interaction | Combined Group Fraud Rate |
|---|---:|
| Foreign transaction + IP mismatch | 25.89% |
| VPN usage + IP mismatch | 43.71% |

These findings were treated as hypotheses rather than evidence of causal relationships or guaranteed predictive improvements.

### 7.3 Feature Selection

A feature selection workflow was implemented to investigate the contribution of individual predictors.

The repository includes backward feature selection experiments and feature configuration files for different modeling scenarios.

Feature engineering and selection experiments are evaluated against consistent validation splits to make performance comparisons more meaningful.

**Important:** Transformations and feature selection procedures must be fitted using training partitions only to prevent information leakage.

## 8. Machine Learning & Model Development

The modeling workflow focuses on supervised binary classification using reproducible preprocessing pipelines and stratified cross-validation.

### 8.1 Validation Strategy

A five-fold Stratified Cross-Validation strategy was implemented.

The same predefined folds are reused across experiments to ensure consistent comparisons.

The validation configuration includes:

- StratifiedKFold.
- Five folds.
- Random seed: 42.
- Out-of-fold (OOF) prediction generation.
- Fold-level performance tracking.

Preprocessing operations are integrated into modeling pipelines to prevent information leakage between training and validation partitions.

### 8.2 Baseline Model

A Logistic Regression model was established as the initial benchmark.

The preprocessing pipeline includes:

| Feature Type | Processing |
|---|---|
| Numerical | StandardScaler |
| Categorical | OneHotEncoder |
| Boolean | Passthrough |

The 24 original predictive features produce 54 transformed columns.

**Baseline cross-validation results:**

| Metric | Mean Validation Score | Standard Deviation |
|---|---:|---:|
| ROC-AUC | 0.941879 | 0.003857 |
| Average Precision | 0.489782 | 0.009688 |

These results provide a reference point for subsequent modeling and feature engineering experiments.

### 8.3 Gradient Boosting Models

The project also includes experiments with gradient boosting algorithms:

- LightGBM.
- XGBoost.

Different feature representations are evaluated:

- Original features.
- Engineered features.
- Selected features.

This enables comparisons between model families and feature configurations under the same cross-validation framework.

### 8.4 Model Evaluation

The evaluation workflow includes:

- ROC-AUC.
- Average Precision.
- Training and validation performance.
- Fold-level metrics.
- Out-of-fold predictions.
- Threshold-dependent precision and recall.
- Risk segmentation.
- Quantile-based and fixed-width risk bins.

Although ROC-AUC is the official competition metric, threshold-dependent metrics are also examined to better understand the operational implications of fraud detection.

## 9. Experiment Tracking & Reproducibility

MLflow is integrated into the modeling workflow to organize and track machine learning experiments.

The implementation uses a local SQLite backend for experiment metadata and stores experiment artifacts in the repository's MLflow tracking directory.

Tracked outputs include:

- Experiment configurations.
- Model evaluation metrics.
- Cross-validation results.
- Out-of-fold predictions.
- Feature selection results.
- Feature configurations.
- Evaluation plots and CSV reports.

YAML configuration files are used to define experiment parameters and maintain consistent modeling configurations.

Predefined validation splits are stored separately, allowing experiments to reuse identical data partitions.

This structure facilitates experiment comparison, reproducibility, and systematic model development.

## 10. Technology Stack

| Technology | Application |
|---|---|
| Python | Main programming language. |
| Pandas | Data manipulation and analysis. |
| NumPy | Numerical computing. |
| SciPy | Statistical analysis. |
| Matplotlib | Data visualization. |
| Seaborn | Statistical visualization. |
| PostgreSQL | Relational database management. |
| SQL | Data validation and analytical queries. |
| Metabase | Interactive dashboards and data exploration. |
| Scikit-learn | Preprocessing, pipelines, feature selection, and validation. |
| LightGBM | Gradient boosting classification. |
| XGBoost | Gradient boosting classification. |
| MLflow | Experiment tracking and artifact management. |
| YAML | Experiment configuration. |
| Jupyter Notebook | Exploratory analysis and experimentation. |
| Git | Version control. |
| GitHub | Repository hosting and documentation. |

## 11. Repository Structure

```text
credit-card-fraud-detection/
│
├── configs/
│   └── experiments/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── splits/
│
├── docs/
│   ├── 01_eda_findings.md
│   ├── 02_train_test_distribution_shift_findings.md
│   ├── 03_distribution_analysis_findings.md
│   ├── 04_feature_engineering_eda_credit_card_fraud.md
│   └── ...
│
├── notebooks/
│   ├── 01_visual_eda.ipynb
│   ├── 02_distribution_shift.ipynb
│   ├── 03_distribution_analysis.ipynb
│   ├── 04_modeling_baseline.ipynb
│   └── 05_feature_engineering_exploration.ipynb
│
├── reports/
│   ├── figures/
│   └── modeling/
│
├── scripts/
│   ├── train.py
│   ├── predict.py
│   ├── run_benchmark.py
│   └── run_feature_selection.py
│
├── sql/
│   ├── schema.sql
│   └── eda.sql
│
├── src/
│   ├── data/
│   ├── database/
│   ├── etl/
│   ├── features/
│   ├── models/
│   └── visualization/
│
├── models/
├── submissions/
├── tests/
│
├── mlruns/
├── mlflow.db
├── requirements.txt
└── README.md
```

## 12. Current Project Status

| Component | Status |
|---|---|
| Project setup and configuration | Completed |
| Kaggle data ingestion | Implemented |
| Data validation | Implemented |
| ETL pipeline | Implemented |
| PostgreSQL database integration | Implemented |
| SQL schema and analytical queries | Implemented |
| Exploratory Data Analysis | Completed |
| Metabase dashboard and visualization | Implemented |
| Distribution analysis | Completed |
| Train/test distribution shift analysis | Completed |
| Feature engineering exploration | Completed |
| Feature engineering experiments | In progress |
| Feature selection | Implemented |
| Logistic Regression baseline | Completed |
| LightGBM modeling | Implemented / experiments available |
| XGBoost modeling | Implemented / experiments available |
| MLflow experiment tracking | Implemented |
| Model benchmarking | In progress |
| Final model selection | Pending |
| Final Kaggle submission and performance analysis | Pending |

## 13. Installation & Setup

### Prerequisites

- Python 3.10 or compatible version.
- PostgreSQL.
- Git.

### Clone the repository

```bash
git clone <repository-url>
cd credit-card-fraud-detection
```

### Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Configure environment variables

Create a `.env` file containing the required database connection parameters.

Refer to `.env.example` for the expected configuration.

### Initialize the database

```bash
python -m src.database.create_database
python -m src.database.apply_schema
```

### Execute the ETL pipeline

```bash
python -m src.etl.run_etl
```

### Run a modeling experiment

```bash
python scripts/train.py --config configs/experiments/logistic_regression.yaml
```

### Generate predictions

```bash
python scripts/predict.py
```

*Note: Execution arguments and database configuration should be checked against the corresponding scripts and environment configuration.*

## 14. Future Improvements

Potential improvements include:

- Further feature engineering and interaction experiments.
- Hyperparameter optimization for gradient boosting models.
- Evaluation of additional model families.
- Probability calibration.
- Model interpretability and feature importance analysis.
- Model ensembling.
- Automated experiment comparison.
- Containerization and standardized execution environments.
- Automated testing and pipeline validation.
- Final model selection and Kaggle performance analysis.

## 15. References

- Yan, Y., Reade, W., & Park, E. (2026). *Predicting Credit Card Fraud*. Kaggle Playground Series S6E11.
- [Kaggle Competition](https://www.kaggle.com/competitions/playground-series-s6e11)
- [PostgreSQL Documentation](https://www.postgresql.org/docs/)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
- [LightGBM Documentation](https://lightgbm.readthedocs.io/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [Metabase Documentation](https://www.metabase.com/docs/)

---

**Project Status:** In Development

**Author:** Kevin Juan Román Rafaele