import joblib
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

def preprocess_new_data(df_new):

    # Load training features
    features = joblib.load("features.pkl")

    # Ordinal encoding
    if "Dietary Habits" in df_new.columns:
        order_diet = [["Unhealthy", "Moderate", "Healthy"]]
        encoder_diet = OrdinalEncoder(categories=order_diet)
        df_new["Dietary Encoded"] = encoder_diet.fit_transform(
            df_new[["Dietary Habits"]]
        )

    # One-hot encoding
    df_new = pd.get_dummies(df_new)

    # Align columns
    df_new = df_new.reindex(columns=features, fill_value=0)

    return df_new
