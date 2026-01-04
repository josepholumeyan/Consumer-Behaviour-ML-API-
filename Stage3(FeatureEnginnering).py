import pandas as pd
import helpers.DA_helper as dah
import joblib
import helpers.model_trainer as mt

monthly_sales=pd.read_csv("data/processed/monthly_sales_with_revenue.csv", encoding="latin1")

def derive_features(df):
    def price_grade(unit_price):
        if unit_price >0 and unit_price <=5:
            return 1
        elif unit_price > 5 and unit_price <= 10:
            return 2
        elif unit_price >10 and unit_price <=20:
            return 3
        elif unit_price >20 and unit_price <=50:
            return 4
        elif unit_price >50 and unit_price <=100:
            return 5
        elif unit_price >100 and unit_price <=500:
            return 6
        else:
            return 7
    def month_to_season(month):
        if month in [12, 1, 2]:
            return 'Winter'
        elif month in [3, 4, 5]:
            return 'Spring'
        elif month in [6, 7, 8]:
            return 'Summer'
        else:
            return 'Fall'
    df["Price_grade"]= df["UnitPrice"].apply(price_grade)
    df["Quantity_trend"] = df["Quantity_t_1"] - df["Quantity_t_2"]
    df["Season"] = df["YearMonth"].str[-2:].astype(int).apply(month_to_season)

lag_cols=["Quantity","UnitPrice","Revenue"]
n_lags=2
monthly_sales.sort_values(["StockCode","YearMonth"], inplace=True)
monthly_sales= dah.add_lag_features(monthly_sales, "StockCode","YearMonth", lag_cols, n_lags)

monthly_sales.dropna(subset=[f"{col}_t_{lag}" for col in lag_cols for lag in range(1, n_lags + 1)], inplace=True)
monthly_sales= dah.add_average_features(monthly_sales, "StockCode", lag_cols)
derive_features(monthly_sales)
monthly_sales.to_csv("data/processed/monthly_sales_with_engineered_features.csv", index=False)
print(f"Dataframe shape after feature engineering: {monthly_sales.shape}")

print("========== pipelining================")
monthly_sales["YearMonth"]= monthly_sales["YearMonth"].str[-2:]
monthly_sales["Month"] = monthly_sales["YearMonth"]
monthly_sales=monthly_sales.drop(columns=["Description","Revenue","YearMonth"])

preprocessor_Quantity = mt.build_preprocessor(monthly_sales, target="Quantity")
joblib.dump(preprocessor_Quantity, "models/preprocessor_Quantity.pkl")
