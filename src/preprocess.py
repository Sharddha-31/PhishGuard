import pandas as pd
from feature_extraction import feature_extraction

if __name__ == "__main__":
    df = pd.read_csv("Data/phishing_urls.csv")

    # Remove missing values
    df = df.dropna(subset=["URL", "label"])

    # Remove duplicate URL-label pairs
    df = df.drop_duplicates(subset=["URL", "label"])

    # Test with 100 URLs first
    df = df.sample(n=100, random_state=42)

    # URL and label lists
    URLs = df["URL"]
    labels = df["label"]

    featureDictionaries = []

    # Extract features and preserve labels
    for url, label in zip(URLs, labels):
        features = feature_extraction(url)
        features["label"] = label
        featureDictionaries.append(features)

    # Convert dictionaries into a DataFrame
    file = pd.DataFrame(featureDictionaries)

    # Save processed dataset
    file.to_csv("Data/processed_dataset.csv", index=False)