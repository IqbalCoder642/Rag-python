
Customer Shopping Behavior — Data Exploration Notebook

This repository contains a dataset and an accompanying exploration notebook:

- `customer_shopping_behavior.csv` — a CSV file containing transaction- and customer-level shopping data (see notes below).
- `dataset.ipynb` — a Jupyter notebook with data loading, cleaning, exploratory analysis, and example visualizations and aggregations.

This README explains what the dataset is, how to open and run the notebook, dependencies, and recommended next steps for analysis.

## About the dataset

The attached CSV contains customer shopping behavior records (transaction-level). Typical fields include timestamps, transaction or order IDs, customer identifiers, product identifiers or categories, pricing and quantity fields, sales channels (online/in-store), and optional demographic or location fields. Use the notebook to inspect the exact column names and data types.

Note: I did not create any folders; files live in the repository root.

## How to run the notebook

1. Create or activate a Python environment. Using conda (recommended):

```powershell
conda create -n rag-py python=3.11 -y
conda activate rag-py
pip install -r requirements.txt
```

If you prefer pip-only environments:

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
```

2. Start Jupyter or open the notebook in VS Code:

```powershell
jupyter lab
# or
# code .  (then open dataset.ipynb in VS Code)
```

3. Open `dataset.ipynb` and run the cells from top to bottom. The notebook contains steps for:
- Loading `customer_shopping_behavior.csv` with `pandas`.
- Inspecting column names, data types, and missing values.
- Basic cleaning (parsing dates, handling nulls, filtering outliers).
- Aggregations and example visualizations (sales over time, top products/customers, channel breakdowns).

## Recommended analysis workflow

- Inspect the first rows and the schema: `df.head()` and `df.info()`.
- Convert timestamp fields to `datetime` and set an index for time series analysis.
- Compute aggregated KPIs: total sales, average order value (AOV), repeat purchase rate, customer lifetime metrics.
- Segment customers by recency/frequency/monetary (RFM) analysis.
- Visualize trends with `matplotlib`/`seaborn` or `plotly`.

## Dependencies

- Python 3.11 (recommended)
- pandas
- matplotlib / seaborn or plotly (used in notebook)
- jupyterlab

See `requirements.txt` for the exact packages used in this workspace. If you open the notebook and a package import fails, install the missing package using `pip install <package>`.

## Data privacy and usage

Treat customer data with care. If the CSV contains personally identifiable information (PII), ensure you follow applicable privacy and compliance rules before sharing or publishing results.

## Next steps (examples)

- Build a reproducible data cleaning script (convert notebook cells to a Python script or a small pipeline).
- Add tests for expected columns and data ranges.
- Export processed datasets into `./data/processed/` for modeling (if you choose to create folders later).

If you'd like, I can:
- Convert the analysis in `dataset.ipynb` into a runnable Python script.
- Add a small example notebook cell that prints column names and summary statistics.
- Produce an analysis summary (top 10 insights) from the dataset.

----
Created to accompany `dataset.ipynb` and the dataset file in the repository root.