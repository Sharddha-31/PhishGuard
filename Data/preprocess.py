import pandas as pd
from feature_extraction import feature_extraction

df = pd.read_csv("dataset/PhiUSIIL_Phishing_URL_Dataset.csv")

df = df[["URL", "label"]]

print(df.head())
print(df.shape)