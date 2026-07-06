# Supply Chain Delivery-Risk Prediction

Predicting which orders are at risk of late delivery using 170K+ real orders from the [DataCo Smart Supply Chain dataset](https://data.mendeley.com/datasets/8gx2fvg2k6/5) — with a leakage-safe, time-based validation setup so the results reflect how the model would actually perform in production.

## The problem

**57.3% of all orders in this dataset arrive late.** That's not a tail-risk issue — it's the default outcome. Late deliveries were tied to **$18.08M in sales (57.1% of total order value)** and **$2.14M in profit** across the dataset. The question this project answers: *can we predict which orders are at risk before they ship, so ops can intervene?*

## Key findings (EDA)

| Metric | Value |
|---|---|
| Total orders analyzed (post-cleaning) | 172,765 |
| Overall late-delivery rate | 57.3% |
| Average delay among late orders | 1.65 days |
| Sales tied to late orders | $18.08M (57.1% of total) |
| Profit tied to late orders | $2.14M |

**Late rate by shipping mode** — this was the single biggest surprise in the data:

| Shipping Mode | Late Rate |
|---|---|
| First Class | 100.0% |
| Second Class | 79.8% |
| Same Day | 47.9% |
| Standard Class | 39.8% |

Counterintuitively, **faster shipping modes have dramatically higher late rates** — First Class orders are late 100% of the time in this dataset, likely because tighter scheduled shipment windows leave no slack for delay. This directly shaped which feature the model leans on most (see below).

**Late rate by region (highest)**: Central Africa (60.1%), Western Europe (58.5%), Southern USA (58.5%), South Asia (58.4%), East Africa (58.2%) — late deliveries are broadly distributed rather than concentrated in one region, which is itself a useful finding: this is a scheduling/systemic issue, not a regional logistics problem.

## Modeling approach

The original version of this analysis had two methodology issues common in student projects, both fixed here:

1. **Data leakage** — categorical frequency encoding was originally computed on the full dataset before the train/test split. Fixed by fitting all encodings on the training fold only.
2. **Random train/test split on time-ordered data** — orders were originally split randomly, letting the model implicitly "see" future orders during training. Fixed with a chronological split (train: 2015 – early 2017, test: last ~9 months of 2017–2018), which mirrors how the model would actually be deployed.

SMOTE is applied to the training fold only, after the split, to address class imbalance without leaking test-set information.

## Results

Three models were compared on the same leakage-safe, time-based split:

| Model | ROC-AUC | PR-AUC | Recall @ top 20% flagged |
|---|---|---|---|
| Logistic Regression (baseline) | 0.713 | 0.757 | 29.2% |
| Random Forest | 0.750 | 0.835 | 34.0% |
| **LightGBM (best)** | **0.775** | **0.856** | **34.3%** |

**Operating point:** flagging the riskiest 20% of orders captures **34.3% of all late deliveries** with 98.3% precision — a realistic, actionable threshold for an ops team that can't manually review every order.

**Top delay drivers (SHAP):**
1. `Days for shipment (scheduled)` — by far the strongest driver; tighter scheduled windows correlate with higher delay risk, consistent with the shipping-mode finding above.
2. `order_hour` — time of day the order was placed.
3. `Category Name` — product category.

## Recommendation

Flag the top 20% highest-risk orders (by predicted probability) for proactive intervention — expediting handling or notifying the customer in advance. At this threshold, the model would have caught roughly **1 in 3 late deliveries** in the test period while keeping false positives low (98.3% precision), making it a threshold an ops team could act on without being flooded with false alarms.

## Repo structure

```
Supply_chain/
├── README.md
├── DataCoSupplyChainDataset.zip       # raw data (see below to reproduce)
├── DescriptionDataCoSupplyChain.csv   # column dictionary
└── Supply_chain.ipynb                 # EDA + leakage-safe modeling
```

## How to run

```bash
pip install pandas numpy scikit-learn imbalanced-learn lightgbm shap matplotlib seaborn
jupyter notebook Supply_chain.ipynb
```

The notebook unzips `DataCoSupplyChainDataset.zip` and runs top to bottom: data cleaning → EDA → bottleneck/root-cause analysis → time-based split → leakage-safe encoding → model comparison → SHAP.

## Dataset

[DataCo Smart Supply Chain for Big Data Analysis](https://data.mendeley.com/datasets/8gx2fvg2k6/5) — 180,519 real orders, 53 columns, spanning Jan 2015 – Jan 2018.

## What I'd add next

- SQL (DuckDB) queries reproducing the KPIs above, for the analyst-facing version of this project
- A Power BI dashboard for the late-rate/region/shipping-mode breakdown
- A statistical test (chi-square) confirming shipping mode's relationship with delay is significant, not just correlational
