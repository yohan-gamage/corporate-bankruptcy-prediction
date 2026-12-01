# Bankruptcy Prediction of American Public Companies

### A Comparative Machine Learning Study

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white) ![Machine Learning](https://img.shields.io/badge/Domain-Financial%20Analytics-174B65)

## Project overview

This academic project investigates how machine learning can support corporate bankruptcy prediction using historical financial information. It partially reproduces and extends an existing research study by comparing classical and ensemble classifiers, addressing class imbalance, tuning the selected model and examining generalization.

The project was completed for DA2111 — Statistical and Machine Learning at the University of Moratuwa.

## Research background

Samara, K., & Shinde, A. (2025). Bankruptcy Prediction Using Machine Learning and Data Preprocessing Techniques. *Analytics, 4*(3), 22. https://doi.org/10.3390/analytics4030022

The original study reported approximately 95% accuracy for Random Forest. This implementation focuses on course-relevant classifiers and adds further model comparisons and validation experiments. It is not an exact replication or a new peer-reviewed publication.

## Dataset

American Companies Bankruptcy Prediction Dataset (available on Kaggle).

| Attribute | Description |
|---|---|
| Observations | 78,682 firm-year records |
| Period | 1999–2018 |
| Original financial features | 18 |
| Alive | 73,462 (93.37%) |
| Failed | 5,220 (6.63%) |

The dataset is highly imbalanced, making minority-class recall and F1-score particularly important. Dataset rights remain with the respective owners.

## Methodology

- Exploratory data analysis and financial ratio engineering
- Random Forest-based feature selection
- Stratified 80:20 training and testing split
- Imputation, outlier handling and feature scaling
- SMOTE applied to training data only
- Classifier comparison using accuracy, precision, recall, F1-score and ROC-AUC
- RandomizedSearchCV hyperparameter tuning with three-fold cross-validation
- Firm-grouped and out-of-time validation

## Models evaluated

Logistic Regression, SVM (RBF), Random Forest, XGBoost, Decision Tree, KNN, LDA, QDA, Naive Bayes, AdaBoost and Gradient Boosting. ANN and RNN from the original paper were outside the scope of this implementation.

## Results

| Model | Failed-class F1-score |
|---|---:|
| Random Forest | **0.351** |
| XGBoost | 0.273 |
| Decision Tree | 0.239 |
| KNN | 0.225 |
| SVM (RBF) | 0.186 |
| Logistic Regression | 0.156 |

Random Forest achieved the highest failed-class F1-score in the reported comparison, with approximately 89% accuracy and 0.829 ROC-AUC.

### Hyperparameter tuning

| Metric | Baseline Random Forest | Tuned Random Forest |
|---|---:|---:|
| Failed-class recall | 44.8% | 46.7% |
| Failed-class F1-score | 0.351 | 0.347 |

Tuning improved recall but slightly reduced F1-score, illustrating the trade-off between identifying more failed firms and generating false positives.

### Generalization

Firm-grouped validation yielded a failed-class F1-score of 0.184, while out-of-time validation yielded 0.128. These results suggest that prediction on unseen firms and later periods is more challenging than random-split evaluation suggests.

## Business relevance

Bankruptcy prediction can support credit risk assessment, financial due diligence and early-warning systems. However, high overall accuracy does not necessarily indicate reliable detection of financially distressed firms. This project is educational and is not a production-ready financial decision system.

## Repository structure

```text
corporate-bankruptcy-prediction/
├── README.md
├── notebooks/
│   └── bankruptcy_prediction.ipynb
├── data/
├── presentation/
│   └── project_presentation.pdf
├── reports/
│   └── implementation_report.pdf
└── requirements.txt
```

## Getting started

1. Clone or download this repository.
2. Obtain the original dataset from its authorized source and place it in `data/`.
3. Install the dependencies listed in `requirements.txt`.
4. Open the notebook in Jupyter, adjust the dataset path if necessary, and run the cells in order.

## Limitations and future work

- Verify that all learned preprocessing and feature selection steps are fitted within training folds to avoid leakage.
- Optimize classification thresholds using validation data.
- Investigate more recent financial data and temporal validation.
- Explore model explainability using SHAP.
- Evaluate the financial costs of false positives and false negatives.

## Acknowledgements

Credit to Samara and Shinde (2025) for the original research and to the dataset creators. This repository documents an academic implementation and extension of their work.
