# income-category-prediction-ml
Machine Learning · Python · Scikit-learn · Census Data


# Income Category Prediction from Census Data

## About the Project

This project uses Machine Learning to predict whether a person's annual income is above $50K or $50K and below, using demographic, educational and employment-related data.

The project uses the Adult Census Income dataset and compares different Machine Learning algorithms.

## Objectives

- Explore and analyse census data.
- Perform data preprocessing.
- Train multiple Machine Learning models.
- Compare model performance.
- Perform feature selection and hyperparameter tuning.
- Analyse model performance across subgroups.

## Dataset

- **Dataset:** Adult Census Income Dataset
- **Source:** UCI Machine Learning Repository
- **Records:** 48,842
- **Input attributes:** Demographic, education and employment-related attributes.
- **Target:** Income (≤50K or >50K)

## Machine Learning Models

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest
- Gradient Boosting
- Support Vector Machine (SVM)

## Experiments

- **Experiment A:** Basic vs Improved Preprocessing
- **Experiment B:** Logistic Regression vs Tree-Based Models
- **Experiment C:** All Features vs Selected Features
- **Experiment D:** Default vs Optimized Hyperparameters
- **Experiment E:** Subgroup Analysis

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix

## Reported Results

The tuned Gradient Boosting model achieved the following reported results:

| Metric | Score |
|---|---:|
| Accuracy | 87.68% |
| Precision | 79.02% |
| Recall | 66.04% |
| F1-Score | 71.95% |
| ROC-AUC | 93.04% |

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Project Structure

```text
income-category-prediction-ml/
├── notebooks/
├── figures/
├── report/
├── income_prediction_project3_simple.py
├── requirements.txt
└── README.md
```

## Limitations

- The dataset is based on historical census data.
- Income classes are imbalanced.
- Model performance can differ across subgroups.
- Potential bias may exist in the dataset.
- Predictions should not be used to make decisions about individuals.

## Conclusion

This project compares multiple Machine Learning models for income category prediction. The experiments demonstrate how preprocessing, feature selection and hyperparameter tuning can affect model performance.

## References

- UCI Machine Learning Repository – Adult Dataset
- Scikit-learn Documentation
- Python Data Science Libraries

---

**Academic Machine Learning Project**
