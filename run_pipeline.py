import pandas as pd
from pathlib import Path

base = Path(__file__).resolve().parents[1]
raw = base / "raw"
out = base / "output"
out.mkdir(parents=True, exist_ok=True)

def clean_columns(df):
    df.columns = (
        df.columns.str.strip()
                  .str.lower()
                  .str.replace(" ", "_", regex=False)
    )
    return df

sales = clean_columns(pd.read_csv(raw / "sales_raw.csv"))
production = clean_columns(pd.read_csv(raw / "production_raw.csv"))
quality = clean_columns(pd.read_csv(raw / "quality_raw.csv"))

required = {
    "sales": {"order_id","customer","product_family","order_date","order_value"},
    "production": {"order_id","production_status","completion_date","lead_time_days"},
    "quality": {"order_id","ncr_count","leak_test_result"},
}

for name, df in {"sales": sales, "production": production, "quality": quality}.items():
    missing = required[name] - set(df.columns)
    if missing:
        raise ValueError(f"{name} missing columns: {missing}")

final_df = sales.merge(production, on="order_id", how="left").merge(quality, on="order_id", how="left")

final_df["order_date"] = pd.to_datetime(final_df["order_date"])
final_df["completion_date"] = pd.to_datetime(final_df["completion_date"])
final_df["is_delayed"] = final_df["production_status"].eq("Delayed")
final_df["quality_flag"] = final_df["ncr_count"].fillna(0).gt(0) | final_df["leak_test_result"].eq("Fail")

final_df.to_csv(out / "final_dataset.csv", index=False)

summary = final_df.groupby("product_family").agg(
    orders=("order_id", "count"),
    revenue=("order_value", "sum"),
    avg_lead_time=("lead_time_days", "mean"),
    delay_rate=("is_delayed", "mean"),
    quality_issue_rate=("quality_flag", "mean"),
).reset_index()

summary.to_csv(out / "summary_by_product_family.csv", index=False)

print("Pipeline completed.")
print(f"Saved: {out / 'final_dataset.csv'}")
print(f"Saved: {out / 'summary_by_product_family.csv'}")
