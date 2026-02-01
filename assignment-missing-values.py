import numpy as np
import pandas as pd
#---------------------------------------------------------------------------------
# 1) Load/define a partially observed dataset
#---------------------------------------------------------------------------------

raw = {
    "age": [25, "N/A", 40, 33, "?"],
    "income": [50000, 60000, None, "unknown", 80000],
    "churned": [0, 1, 0, 1, 0]
}
df_raw = pd.DataFrame(raw)

#---------------------------------------------------------------------------------
# 2) TODO: Normalize custom missing tokens to NaN
#---------------------------------------------------------------------------------

missing_tokens = ["N/A", "NA", "not reported", "unknown", "?"]
df = df_raw.replace(missing_tokens, np.nan)

#---------------------------------------------------------------------------------
# 3) TODO: Create missing_summary(df) returning per-column and per-row missingness
#---------------------------------------------------------------------------------

def missing_summary(df):
    per_column = df.isna().mean() * 100
    per_row = df.isna().mean(axis=1) * 100

    return {
        "per_column_%": per_column,
        "per_row_%": per_row
    }
summary = missing_summary(df)

#---------------------------------------------------------------------------------
# 4) TODO: Version A: drop rows with missing in key columns (e.g., age, income)
#---------------------------------------------------------------------------------

df_A = df.dropna(subset=["age", "income"])

#---------------------------------------------------------------------------------
# 5) TODO: Version B: impute numeric columns + add missing indicators
#---------------------------------------------------------------------------------

df_B = df.copy()
df_B["age"] = pd.to_numeric(df_B["age"], errors="coerce")
df_B["income"] = pd.to_numeric(df_B["income"], errors="coerce")

df_B["age_missing"] = df_B["age"].isna().astype(int)
df_B["income_missing"] = df_B["income"].isna().astype(int)

df_B["age"].fillna(df_B["age"].mean(), inplace=True)
df_B["income"].fillna(df_B["income"].mean(), inplace=True)

#---------------------------------------------------------------------------------
# 6) TODO: Compare basic statistics or a simple model between A and B
#---------------------------------------------------------------------------------

print("--- Version A ---")
print(df_A)
print("\n--- Version B ---")
print(df_B)