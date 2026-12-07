# ADHD Classification Using Machine Learning and fMRI Features

## Overview

This project develops and evaluates machine learning models for **ADHD classification and Sex classification** using engineered features, indicator variables, and fMRI-derived features.

The primary objective is to build a reliable classification framework, compare multiple machine learning algorithms, and investigate intersectional performance for the Female + ADHD subgroup.

The project combines conventional machine learning, gradient-boosted decision trees, dimensionality reduction, sample weighting, and nested cross-validation to obtain robust performance estimates.

## Objectives

- Develop machine learning models for ADHD classification.
- Build an independent classifier for Sex prediction.
- Compare linear and nonlinear machine learning algorithms.
- Incorporate engineered features, indicator variables, and fMRI PCA components.
- Investigate intersectional performance for Female + ADHD observations.
- Develop a target-specific weighted soft-voting ensemble.
- Evaluate generalization performance using nested cross-validation.

## Machine Learning Models

Four model configurations are evaluated.

| Model | Architecture | Feature Processing |
|---|---|---|
| Majority Classifier | Dummy Classification | Baseline preprocessing |
| Logistic Regression | Linear Classification | No PCA |
| LightGBM | Gradient Boosted Decision Trees | Engineered FE + Indicators + fMRI PCA |
| XGBoost | Gradient Boosted Decision Trees | Engineered FE + Indicators + fMRI PCA |

### 1. Majority Class Baseline

A DummyClassifier using the `most_frequent` strategy establishes baseline performance.

It predicts the most frequent class in the training dataset and provides a reference for evaluating whether the trained models learn meaningful patterns.

### 2. Logistic Regression

Logistic Regression provides a linear classification baseline.

It estimates class probabilities using the logistic function and helps assess whether the input features contain approximately linear predictive relationships.

### 3. LightGBM

LightGBM is a gradient-boosting framework based on decision trees.

It captures nonlinear relationships and feature interactions while using regularization and subsampling to control overfitting.

### 4. XGBoost

XGBoost is another gradient-boosting algorithm that incorporates regularization into its optimization objective.

It is evaluated using the same engineered feature-processing strategy as LightGBM to compare their predictive performance.

## Feature Engineering and Preprocessing

The project uses different preprocessing configurations depending on the model.

**Feature-processing components include:**

- Engineered features (FE).
- Additional indicator variables.
- fMRI-derived features.
- Principal Component Analysis (PCA) for dimensionality reduction.
- Model-specific preprocessing pipelines.

Logistic Regression is evaluated without PCA, while LightGBM and XGBoost use engineered features, indicators, and fMRI PCA.

Preprocessing transformations are fitted within the cross-validation training folds to minimize data leakage.

## Multi-Target Classification Framework

Two independent binary classification tasks are performed:

1. **ADHD Classification:** Predicts ADHD status.
2. **Sex Classification:** Predicts the encoded Sex class.

Each model configuration contains a separate classifier for each prediction task.

Both classifiers use the same preprocessing configuration for a given model.

## Intersectional Sample Weighting

To increase the contribution of the Female + ADHD subgroup during training, sample weighting is implemented.

The sample-weighting strategy is:

\[
w_i =
\begin{cases}
2, & ADHD_i=1 \land Sex_i=1\\
1, & \text{Otherwise}
\end{cases}
\]

This weighting is applied to the training observations only.

The same sample weights are passed to both ADHD and Sex classifiers.

The objective is to investigate whether increased training emphasis on this intersectional subgroup improves predictive performance.

Note: The interpretation of encoded Sex class 1 depends on the dataset's target encoding.

## Cross-Validation Strategy

### 5-Fold Stratified Cross-Validation

All four model configurations are evaluated using the same five cross-validation folds.

`StratifiedKFold` is configured with:

- Number of folds: 5
- Shuffling: Enabled
- Fixed random seed: Used for reproducibility
- Stratification: Joint ADHD-Sex categories

Using identical folds ensures a consistent comparison between model configurations.

### Out-of-Fold Predictions

Out-of-fold (OOF) probabilities are generated for both classification tasks.

Each development observation receives a prediction from a model that was not trained on that observation.

These predictions are stored for subsequent ensemble-related analysis.

## Final Ensemble: Target-Specific Weighted Soft Voting

A weighted soft-voting ensemble combines Logistic Regression, LightGBM, and XGBoost.

Instead of selecting a single model, predicted probabilities from the three classifiers are combined using predefined weights.

### ADHD Ensemble Weights

| Model | Weight |
|---|---:|
| Logistic Regression | 0.25 |
| LightGBM | 0.35 |
| XGBoost | 0.40 |
| **Total** | **1.00** |

### Sex Ensemble Weights

| Model | Weight |
|---|---:|
| Logistic Regression | 0.70 |
| LightGBM | 0.15 |
| XGBoost | 0.15 |
| **Total** | **1.00** |

### Weighted Probability Calculation

For ADHD:

\[
P_A = 0.25P_{M1}+0.35P_{M2}+0.40P_{M3}
\]

For Sex:

\[
P_S = 0.70P_{M1}+0.15P_{M2}+0.15P_{M3}
\]

The final binary predictions are generated using target-specific probability thresholds.

### Nested Cross-Validation

The final ensemble is evaluated using nested cross-validation.

**Outer loop: 5-fold CV**
- Evaluates the complete ensemble procedure.
- Holds out one fold for unbiased evaluation.
- Refits all three base models on the outer training data.

**Inner loop: 4-fold CV**
- Generates inner out-of-fold probabilities.
- Optimizes ADHD and Sex classification thresholds independently.
- Uses only outer-training observations.

The threshold search evaluates 81 candidate values between 0.38 and 0.70.

This approach prevents the outer validation fold from influencing threshold selection.

**Important:** Ensemble weights are fixed design choices selected using development/CV results only. Hold-out test data is never used to select ensemble weights or thresholds.

## Evaluation Metrics

The models are evaluated using the following metrics:

| Metric | Purpose |
|---|---|
| Weighted F1-score | Measures precision-recall balance while accounting for class support |
| Accuracy | Measures the proportion of correct predictions |
| Project Score | Measures overall performance using the project's evaluation function |
| Mean ± Standard Deviation | Summarizes cross-validation performance and variability |

Both ADHD and Sex classification performances are evaluated independently.

The final ensemble is additionally evaluated using outer-fold project scores.

## Results

### Individual Model Comparison

The following table summarizes the expected reporting format. Replace the placeholders with actual experimental results.

| Model | ADHD Weighted F1 | Sex Weighted F1 | Project Score |
|---|---|---|---|
| Majority Classifier | TBD | TBD | TBD |
| Logistic Regression | TBD | TBD | TBD |
| LightGBM | TBD | TBD | TBD |
| XGBoost | TBD | TBD | TBD |

### Final Ensemble Results

Report the mean and standard deviation across five outer folds.

| Metric | Mean ± SD |
|---|---|
| ADHD F1-score | TBD |
| Sex F1-score | TBD |
| Project Score | TBD |
| ADHD Accuracy | TBD |
| Sex Accuracy | TBD |


This is a suggested structure; adapt it to the actual repository.

## Installation

Clone the repository:

```bash
git clone <YOUR_REPOSITORY_URL>
cd ADHD-Classification
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the environment:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux/macOS:**

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Core libraries used in the implementation include:

```text
numpy
pandas
scikit-learn
lightgbm
xgboost
```

Additional dependencies may be required depending on the preprocessing and feature-engineering implementation.

## Reproducibility

The experimental framework incorporates several reproducibility measures:

- Fixed random seeds.
- Identical cross-validation folds across model configurations.
- Fresh estimator instances using `sklearn.clone()`.
- Fold-specific preprocessing.
- Explicit model hyperparameters.
- Single-threaded model execution where configured.
- Saved fold-level ensemble evaluation results.

## Limitations and Future Improvements

Potential future research directions include:

- Evaluating macro F1-score alongside weighted F1-score.
- Investigating subgroup-specific precision, recall, and F1-score.
- Evaluating probability calibration.
- Comparing alternative class-weighting strategies.
- Performing repeated nested cross-validation.
- Investigating feature importance and model interpretability using SHAP.
- Evaluating robustness across independent datasets.
- Studying fairness and generalization across demographic subgroups.

## Disclaimer

This project is intended for academic and research purposes.

The developed machine learning models are experimental and are not intended to replace clinical assessment, professional diagnosis, or medical decision-making.

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- LightGBM
- XGBoost
- Principal Component Analysis
- Stratified Cross-Validation
- Weighted Soft Voting
- Nested Cross-Validation

## Author

**Vinay Sharma**

B.Tech – Smart Manufacturing

IIITDM Kancheepuram

GitHub: <YOUR_GITHUB_PROFILE_URL>

---

*This repository demonstrates an experimental machine learning framework for ADHD and Sex classification using engineered features, fMRI-derived representations, and ensemble learning.*
