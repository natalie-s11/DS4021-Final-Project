# DS4021-Final-Project
Machine Learning II Final Project

Group 4 
Group Members: Kaitlin Luu, Natalie Schweickert, James Torgerson

**Overview:** In this project, we predict whether a borrower will experience serious delinquency within two years (`dlq_2yrs`) from credit-related features. Each group member tuned different models with 5-fold stratified cross-validation (ROC-AUC). The best model overall (Gradient Boosting) was refit on the full training set and evaluated once on a held-out reporting set. Our results are summarized in `final_report.pdf`. The best model overall (Gradient Boosting) was refit on the full training set and evaluated once on the held-out reporting set, where we report ROC-AUC, PR-AUC, accuracy, precision, recall, and F1.

## Explain Contents of the Repo

### Section 1: Software and platform

- python 3.14.3
- Jupyter Notebooks: Executed in Visual Studio Code using the Jupyter extension
- pandas 3.1.1
- numpy 2.5.5
- scikit-learn 1.9.1
- matplotlib 3.11.2
- seaborn 0.13.2
- torch 2.14.0
- operating system: Linux and Windows


### Section 2: A map of your documentation

```text
DS4021-Final-Project/
│
├── Data/
│   ├── reporting.csv
│   └── training.csv
│
├── Notebooks/
│   ├── Individual Student Work/
│   │   ├── Student1.ipynb
│   │   ├── Student2.ipynb
│   │   └── Student3.ipynb
│   │
│   ├── Descriptive Analysis Notebook.ipynb
│   │
│   └── Final Reporting-Set Evaluation Notebook.ipynb
│
├── Output/
│   └── Blank.txt
│
├── Credit Risk Benchmark Dataset.csv
│
├── README.md
│
├── Split_OG_Dataset.py
│
└── final_report.pdf
```


### Section 3: Group Member Responsibilities

| Group Member | Individual Modeling Task | Individual Notebook |
|---|---|---|
| Natalie Schweickert | A penalized linear model (Ridge, Lasso, or ElasticNet) AND a Support Vector Machine (SVM) | Student1.ipynb |
| Kaitlin Luu | Two ensemble methods: one Bagging-type model (e.g., Random Forest) AND one Boosting-type model (e.g., Gradient Boosting) | Student2.ipynb |
| James Torgerson | One neural network implemented and trained in PyTorch | Student3.ipynb |


