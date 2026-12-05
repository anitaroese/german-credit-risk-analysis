# Predicting Credit Risk: German Credit Analysis

Which loan applicants should a bank approve? This project uses the German Credit dataset to build classification models that predict whether an applicant will repay, then picks the model and approval rule that give the bank the **highest net profit**. Accuracy alone is a poor guide here.

**Main result:** approving every applicant would **lose 32,000 DM**. Logistic regression with a 0.90 probability cutoff **earns 5,300 DM** on the same applicants.

## The Business Problem

A bad loan costs the bank much more than a good loan earns:

| Decision | Good applicant | Bad applicant |
|---|---|---|
| Approve | +100 DM | −500 DM |
| Reject | 0 | 0 |

*Source: Shmueli et al., Table 21.5*

A bad loan costs five times what a good loan earns, so a model that looks accurate can still lose money. The models are compared by net profit, and the approval cutoff is adjusted to match these unequal costs.

## Data

- **Source:** German Credit dataset from *Data Mining for Business Analytics* (Shmueli et al., Chapter 21), adapted from the [Statlog German Credit data](https://archive.ics.uci.edu/dataset/144) in the UCI Machine Learning Repository
- **Size:** 1,000 past applicants with 30 predictors (finances, credit history, loan purpose, employment, housing, personal information)
- **Target:** `RESPONSE`, where 1 = good credit (70%) and 0 = bad credit (30%)

## Approach

1. **Data cleaning and preparation:** checked for missing values, duplicates, invalid codes, and outliers. Outliers were kept because they were realistic values and carried a higher rate of bad credit. I created a `MONTHLY_PAYMENT` ratio, one-hot encoded the categorical variables, and split the data 60/40 (training/validation), stratified on the target.
2. **Exploratory analysis:** compared bad credit rates across groups and looked at correlations between the numeric variables.
3. **Models:** logistic regression, a classification tree (pruned to avoid overfitting), and a neural network.
4. **Evaluation:** built confusion matrices, calculated net profit, and tested probability cutoffs from 0.50 to 0.95.

## Results

| Model | Net profit at 0.5 cutoff | Best cutoff | Best net profit |
|---|---|---|---|
| **Logistic regression** | −4,900 DM | **0.90** | **5,300 DM** |
| Classification tree | −24,100 DM | 0.95 | 2,900 DM |
| Neural network | −14,300 DM | 0.80 | 200 DM |

*Results on the 400-applicant validation set.*

**Key findings:**

- **All three models lose money at the default cutoff of 0.5,** even with accuracies between 72% and 77%. They only become profitable when the cutoff is raised.
- **The best rule approves only 34% of applicants** (137 of 400). Only 10% of those approved are bad credit, compared with 30% overall.
- **Checking account status is the strongest driver of credit risk.** It shows up as the largest difference in bad credit rates, the tree's first split, and the largest logistic regression coefficient. Loan duration, credit history, savings, and loan purpose also matter.
- **The simpler model won.** With only 600 training applicants, the full tree and the neural network overfit, and logistic regression performed best.

## Recommendations

- Use logistic regression with a high cutoff (0.90) for automatic approvals.
- Send borderline applicants to manual review instead of rejecting them outright.
- Remove sensitive variables (sex, marital status, age, foreign-worker status) before using the model in real lending decisions.

## Limitations

- The best cutoff was chosen and evaluated on the same validation set, so the profit estimate is somewhat optimistic.
- The dataset is small (1,000 applicants) and old (one German bank, Deutsche Marks).
- Profit values are fixed averages and don't depend on the size of each loan.
- Credit ratings were assigned by people and may contain human bias.

## Repository Structure

```
german-credit-risk-analysis/
├── data/
│   └── GermanCredit.csv
└── notebooks/
    └── ROESE_CourseProject.ipynb   # full analysis and report
```

## How to Run

1. Clone the repository:
   ```
   git clone https://github.com/anitaroese/german-credit-risk-analysis.git
   ```
2. Install the required libraries (all are included in Anaconda):
   ```
   pip install pandas numpy matplotlib seaborn scikit-learn jupyter
   ```
3. Open `notebooks/ROESE_CourseProject.ipynb` in Jupyter and run all cells.

## Tools

Python · pandas · NumPy · matplotlib · seaborn · scikit-learn · Jupyter Notebook

## Author

**Anita Roese**, Computer Science (data focus), Xavier University of Louisiana
Course project for CPSC 3603 Data Analytics, Fall 2026

## References

- Shmueli, G., Bruce, P. C., Gedeck, P., & Patel, N. R. *Data Mining for Business Analytics: Concepts, Techniques, and Applications in Python*. Wiley. Chapter 21: German Credit case.
- Hofmann, H. (1994). Statlog (German Credit Data). UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/144
