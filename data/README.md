# Data

## Iranian Churn (included)

`raw/customer_churn_iran.csv` is the original file from the UCI Machine Learning Repository, unchanged.

* Source: https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset
* Citation: Iranian Churn [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5JW3Z
* License: Creative Commons Attribution 4.0 International (CC BY 4.0)
* 3,150 rows, 13 inputs and a churn label. Inputs are aggregated over the first nine months; the label is the status at month twelve.

Cleaning done in code (`src/churnlab/data.py`), not in the file: 300 exact duplicate rows removed, columns renamed, `Status` and `Tariff Plan` recoded to 0/1 flags, `Age` dropped because it repeats `Age Group`.

## Orange Belgium churn uplift (not included)

* Source: OpenML dataset 45580, "churn-uplift-mlg", https://www.openml.org/d/45580
* Paper: Verhelst, T., Mercier, D., Shrestha, J. and Bontempi, G. (2023). A churn prediction dataset from the telecom sector: a new benchmark for uplift modeling. arXiv:2312.07206
* License: CC BY-NC-ND. Because of the NoDerivatives and NonCommercial terms, the file is not stored here.
* Download it with `python scripts/download_orange.py`. It is saved to `data/external/`, which git ignores.
