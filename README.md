# Who should a retention team call?

Churn prediction, reason codes, campaign targeting and an uplift check on two public telecom datasets.

**Project page with an interactive campaign simulator:** https://joanna20carrion.github.io/Churn-Retention-Lab/

![Profit by share of customers contacted](reports/figures/profit_curve.png)

## Summary

A mobile operator can call only part of its customer base each month with a retention offer. This project answers three questions:

1. **Who is likely to leave?** A blend of LightGBM and CatBoost reaches a test ROC-AUC of 0.988 on the Iranian Churn dataset (UCI).
2. **Why?** SHAP values are grouped into six business areas and turned into a reason code per customer. Falling usage, an inactive account and complaints explain most of the risk.
3. **Whom to call, and does the call help?**
   * When the team can call 10% of customers, ranking by expected loss (churn probability times customer value) earns 42% more than ranking by probability alone.
   * On a real campaign with a random control group (Orange Belgium, OpenML 45580), the call lowered churn by about 2.5 points in the riskiest 20% of the target and had no clear effect elsewhere. Three uplift models did not beat a simple risk ranking.

## Results

### Churn model (Iranian Churn, 2,850 customers after removing duplicates)

| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Top-decile lift |
|---|---|---|---|---|
| Logistic regression | 0.936 | 0.933 | 0.781 | 5.1 |
| LightGBM | 0.987 | 0.986 | 0.943 | 6.2 |
| XGBoost | 0.986 | 0.985 | 0.939 | 6.2 |
| CatBoost | 0.988 | 0.987 | 0.945 | 6.2 |
| **Blend (0.3 LightGBM + 0.7 CatBoost)** | **0.988** | **0.988** | **0.947** | **6.2** |

70/30 stratified split, 5-fold stratified cross-validation on the 70%, seed 42. Without the two strongest flags (complaint and inactive account) LightGBM still reaches 0.975; a rule using only those flags reaches 0.854.

### Campaign at 10% capacity (855 test customers)

| Strategy | Churners reached | Profit (value units) |
|---|---|---|
| Expected loss (probability x value) | 79 | 4,521 |
| Probability only | 84 | 3,188 |
| Rule: complaint or inactive | 43 | 2,840 |
| Random list (one draw) | 10 | -200 |

Assumptions (Verbraken et al., 2013): 30% of contacted churners accept, the offer costs 5% of the customer's value, each call costs 2 value units. A sensitivity grid in notebook 01 shows the campaign stays profitable from 10% to 50% acceptance and from 2% to 20% offer cost.

### Uplift (Orange Belgium, 11,896 customers, 75.7% called)

| Risk group | Churn, not called | Churn, called | Change |
|---|---|---|---|
| 1 (highest risk) | 14.5% | 12.0% | -2.5 pts |
| 2 | 1.6% | 2.7% | +1.1 pts |
| 3 | 1.2% | 1.3% | 0.0 pts |
| 4 | 0.5% | 0.6% | +0.1 pts |
| 5 (lowest risk) | 0.2% | 0.2% | 0.0 pts |

Average churn reduction over the whole target: 0.28 points (95% bootstrap interval -0.50 to 1.07), so not clearly different from zero. For group 1 the 90% interval of the reduction is -0.2 to 5.3 points.

## Repository

```
Churn-Retention-Lab/
├── data/
│   ├── raw/customer_churn_iran.csv     UCI Iranian Churn, CC BY 4.0
│   └── README.md                       sources, licenses, cleaning
├── docs/                               GitHub Pages site (index.html + assets)
├── notebooks/
│   ├── 01_churn_prediction_iran.ipynb  EDA, models, SHAP, campaign simulation
│   └── 02_uplift_orange_belgium.ipynb  control group, uplift models, risk groups
├── reports/figures/                    all charts as PNG
├── scripts/
│   ├── download_orange.py              fetches OpenML 45580 (not redistributed)
│   └── build_site.py                   builds docs/index.html from site/template.html
├── site/template.html                  page template
├── src/churnlab/                       reusable code
│   ├── data.py        loading and cleaning
│   ├── features.py    ratios and business-area mapping
│   ├── models.py      classifiers, CV, blend weights, metrics
│   ├── explain.py     SHAP grouped into reason codes
│   ├── campaign.py    profit under a contact capacity
│   ├── uplift.py      T-learner, S-learner, class transformation, uplift curves
│   └── plotting.py    shared chart style
└── tests/                              pytest checks for the campaign and data code
```

## Run it

```bash
git clone https://github.com/Joanna20Carrion/Churn-Retention-Lab
cd Churn-Retention-Lab
pip install -r requirements.txt
python scripts/download_orange.py      # only needed for notebook 02
jupyter lab notebooks/
pytest -q
```

Notebook 01 runs in under a minute. Notebook 02 takes about three minutes on two CPU cores (five seeds of 5-fold cross-fitting). After running both, `python scripts/build_site.py Joanna20Carrion` rebuilds the page.

## Limitations

* The Iranian dataset is small and unusually easy to predict. Expect lower scores on a real customer base.
* The source does not state the unit of `Customer Value`, so profits are given in that unit.
* Orange Belgium features are anonymised (PCA components and generic categories), so they cannot be read in business terms.
* The campaign assumptions are taken from the literature, not measured. The simulator on the project page lets you change them.

## Data and references

* Iranian Churn [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5JW3Z. CC BY 4.0.
* Verhelst, T., Mercier, D., Shrestha, J. and Bontempi, G. (2023). A churn prediction dataset from the telecom sector: a new benchmark for uplift modeling. arXiv:2312.07206. Data: OpenML 45580, CC BY-NC-ND.
* Jafari-Marandi, R., Denton, J., Idris, A., Smith, B. K. and Keramati, A. (2020). Optimum profit-driven churn decision making: innovative artificial neural networks in telecom industry. Neural Computing and Applications, 32, 14929-14962.
* Verbraken, T., Verbeke, W. and Baesens, B. (2013). A novel profit maximizing metric for measuring classification performance of customer churn prediction models. IEEE Transactions on Knowledge and Data Engineering, 25(5), 961-973.
* Lundberg, S. M. and Lee, S.-I. (2017). A unified approach to interpreting model predictions. NeurIPS 30.
* Jaskowski, M. and Jaroszewicz, S. (2012). Uplift modeling for clinical trial data. ICML Workshop on Clinical Data Analysis.

## Background

This project extends the approach of my final assignment for the GCI World 2026 program (University of Tokyo). The course data is private and is not used or shared here; everything in this repository runs on public data. I used Claude (Anthropic) as a coding and writing assistant; the analysis choices and conclusions are mine.

Code is released under the MIT License. The datasets keep their own licenses (see `data/README.md`).
