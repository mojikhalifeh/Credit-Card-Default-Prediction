# Credit Card Default Prediction: Statistical Modelling vs Data Mining Classifiers

Can a simple, **interpretable** model predict credit card default as well as data mining classifiers? This project compares an inferential **logistic regression** with **LDA, Naive Bayes, kNN and an RBF SVM** on 30,000 clients of a Taiwanese bank, and replicates the benchmark study by Yeh & Lien (2009).

Credit scoring is a **high-risk AI application under the EU AI Act**, so the project looks at why a client is flagged, not only at accuracy. It uses odds ratios, SHAP and a cost-based decision threshold.

## Key results

- **Best models:** logistic regression with domain-coded repayment status (**81.8% accuracy, AUC 0.763**) and LDA (81.7%, AUC 0.763). A corrected paired t-test found **no significant difference** between them (p = 0.20).
- **Feature engineering beat algorithm choice:** coding repayment status as categories instead of a number raised logistic regression's AUC from 0.734 to 0.763 (p < 0.001). That gain is larger than any difference between classifiers.
- **Strongest risk factor:** being 2 months late in the latest month gives about **10× higher odds of default** (OR = 9.81, 95% CI 8.58–11.20).
- **Better than the base paper** for LDA (82% vs 74% accuracy) and much better calibrated (SSM R² ≥ 0.95 for LR, LDA and kNN, against 0.66–0.88 in the paper).
- **From probability to decision:** a cost-based threshold (approving a defaulter costs 5× more than rejecting a good client) **doubled recall from 35% to 72%** and **cut expected cost by 24%**.
- PCA did not improve any model (accuracy changed by less than 1 percentage point).

| Model | CV accuracy | Test accuracy | AUC | Recall | F1 | SSM R² |
|---|---|---|---|---|---|---|
| Logistic regression (numeric coding) | 0.808 | 0.805 | 0.734 | 0.251 | 0.363 | 0.898 |
| **Logistic regression (domain coding)** | **0.821** | **0.818** | **0.763** | 0.353 | 0.462 | 0.954 |
| LDA | 0.821 | 0.817 | 0.763 | 0.378 | 0.478 | 0.946 |
| Naive Bayes | 0.808 | 0.810 | 0.730 | 0.368 | 0.461 | 0.791 |
| kNN (k = 100) | 0.819 | 0.816 | 0.761 | 0.352 | 0.458 | 0.964 |
| SVM (RBF, C = 0.25) | 0.817 | 0.814 | 0.724 | 0.286 | 0.405 | 0.784 |

*CV: mean of 5-fold × 3 repeated stratified cross-validation. Test: held-out set of 6,000 clients, threshold 0.5.*

| Odds ratios (logistic regression) | ROC curves (test set) |
|---|---|
| ![Odds ratios](assets/odds_ratios.png) | ![ROC curves](assets/roc_curves.png) |

| SHAP explanation of the SVM | Cost-based decision threshold |
|---|---|
| ![SHAP](assets/shap_svm.png) | ![Cost vs threshold](assets/cost_threshold.png) |

More figures: [default rate by repayment status](assets/default_by_repayment.png) · [test accuracy by model](assets/test_accuracy.png) · [calibration](assets/calibration.png) · [comparison with Yeh & Lien](assets/base_paper_comparison.png)

## Research questions

1. **RQ1:** Which client characteristics are associated with default, and how strong are their effects?
2. **RQ2:** Which classifier predicts default best, does PCA help, and do the models reach 80% accuracy?
3. **RQ3:** How do the results compare with the base paper, and how should a probability become a lending decision?

## Methods

- **Pre-analysis:** missing values, duplicates, class balance (22.1% defaults), Kolmogorov–Smirnov normality tests, skewness and outliers, VIF collinearity checks.
- **Statistical tests:** chi-square with Cramér's V, Mann–Whitney U with rank-biserial effect size, and Pearson vs Spearman correlation.
- **Feature engineering:** signed log transform for skewed monetary variables, and domain coding of repayment status (no use, paid in full, revolving, 1, 2 and 3+ months late).
- **Statistical model:** maximum-likelihood logistic regression (statsmodels) with odds ratios and 95% confidence intervals.
- **Classifiers:** LDA, Gaussian Naive Bayes, kNN and RBF SVM (scikit-learn), tuned by cross-validated AUC, each tested with and without PCA.
- **Validation:** stratified 80/20 split, 5-fold × 3 repeated cross-validation, and paired t-tests with the **Nadeau–Bengio correction** for overlapping folds.
- **Calibration:** the Sorting Smoothing Method (SSM) from the base paper.
- **Explainability:** Kernel SHAP for the SVM.
- **Decision making:** a cost-optimal threshold chosen on out-of-fold predictions.

## Dataset

[Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (UCI Machine Learning Repository, Yeh & Lien, 2009). It covers 30,000 clients from April to September 2005, with 23 features: credit limit, demographics, and six months of repayment status, bill amounts and payments. The CSV is included in `data/`.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook credit_default_prediction.ipynb
```
The notebook uses a fixed random seed (42). The SVM is trained on a stratified subset of 10,000 clients to keep run time reasonable.

## Project structure

```
Credit-Card-Default-Prediction/
├── credit_default_prediction.ipynb   # full analysis
├── data/UCI_Credit_Card.csv           # dataset
├── assets/                            # figures used in this README
└── requirements.txt
```

## Tech stack

Python · pandas · NumPy · SciPy · statsmodels · scikit-learn · SHAP · Matplotlib · Seaborn · Jupyter

## Limitations and future work

The data comes from a single bank during Taiwan's 2005 card crisis and covers only six months of history. The 5:1 cost ratio is an assumption, and the SVM was trained on a subset. Next steps: out-of-time testing on newer data, behavioural features such as credit utilisation, real loss figures instead of the assumed cost ratio, and training the SVM on the full data.

## Author

**Mojgan Khalifeh**, MSc Data Science, Ulster University. Built for COM740 Statistical Modelling and Machine Learning (2026).

## References

1. I.-C. Yeh and C.-H. Lien, "The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients," *Expert Systems with Applications*, vol. 36, no. 2, pp. 2473–2480, 2009.
2. S. Lessmann, B. Baesens, H.-V. Seow and L. C. Thomas, "Benchmarking state-of-the-art classification algorithms for credit scoring: An update of research," *European Journal of Operational Research*, vol. 247, no. 1, pp. 124–136, 2015.
3. C. Nadeau and Y. Bengio, "Inference for the generalization error," *Machine Learning*, vol. 52, pp. 239–281, 2003.
4. S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," *NeurIPS*, 2017.
