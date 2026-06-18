# Project 3: Customer Segmentation

## Objective
Use unsupervised learning to discover hidden customer groups in retail marketing data, reduce dimensionality with PCA, prove an optimal K-Means cluster count, and translate clusters into business personas.

## Dataset
- Source file: `C:\Users\karan\Desktop\Decode_labs\project 3\marketing_campaign.csv`
- Raw rows: 2,240
- Modeled rows after cleaning: 2,236
- Missing `Income` values imputed: 24
- Outlier rows removed: 4

## Methodology
1. Parsed dates and engineered customer age, tenure, total spend, purchases, channel shares, children count, spend per purchase, and campaign acceptances.
2. Imputed missing income with the dataset median and removed unrealistic age/income outliers.
3. Standardized numeric and encoded categorical features.
4. Reduced feature space with PCA using SVD.
5. Tested K-Means for K=2 through K=8 and compared inertia plus silhouette score.
6. Selected K=4 and translated clusters into personas.

## Model Selection
| K | Inertia   | Silhouette |
| - | --------- | ---------- |
| 2 | 14,568.37 | 0.455      |
| 3 | 10,694.51 | 0.379      |
| 4 | 9,266.30  | 0.311      |
| 5 | 8,161.02  | 0.292      |
| 6 | 7,158.98  | 0.299      |
| 7 | 6,494.50  | 0.296      |
| 8 | 5,879.79  | 0.300      |

PCA variance explained by PC1-PC2: 37.7%.
PCA variance explained by PC1-PC3: 43.6%.

## Persona Summary
| Persona                     | Customers | Share | Avg_Income | Avg_Total_Spend | Response_Rate |
| --------------------------- | --------- | ----- | ---------- | --------------- | ------------- |
| Premium Loyalists           | 470       | 21.0% | $77,221    | $1,434          | 26.4%         |
| Affluent Omnichannel Buyers | 462       | 20.7% | $64,490    | $987            | 18.6%         |
| Deal-Driven Families        | 430       | 19.2% | $44,684    | $358            | 18.4%         |
| Low-Value Browsers          | 874       | 39.1% | $35,313    | $82             | 5.1%          |

## Files
- `Project_3_Customer_Segmentation.ipynb`: notebook-style project walkthrough.
- `Project_3_Customer_Segmentation_Report.pdf`: concise presentation report.
- `analysis_pipeline.py`: runnable source code that rebuilds the project outputs.
- `clustered_customers.csv`: cleaned customer data with cluster and persona assignments.
- `model_selection_metrics.csv`: K-Means inertia and silhouette scores.
- `persona_summary.csv`: persona-level business summary.
- `charts/`: visual outputs used in the notebook and report.