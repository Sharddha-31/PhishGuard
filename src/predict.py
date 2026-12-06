import pandas as pd
import joblib
from feature_extraction import feature_extraction

model = joblib.load("models/phishing_model.joblib")

def predict_url(userInput):

    # Extract features from the URL
    features = feature_extraction(userInput)

    # Convert the dictionary into a DataFrame
    input_df = pd.DataFrame([features])

    # Select the eight required features
    input_df = input_df.drop (columns= ["domain_name", "protocol"])

    # Generate a prediction
    prediction = model.predict(input_df) 

    # Generate prediction probabilities
    probabilities = model.predict_proba(input_df)

    # Convert numerical prediction into a readable classification
    if prediction[0] == 0:
        classification = "Phishing"
    else:
        classification = "Legitimate"
    
    print(input_df.to_string(index=False))
    print("Classes:", model.classes_)
    print("Raw prediction:", prediction)
    print("Probabilities:", probabilities)

    phishing_probability = probabilities[0][0]
    legitimate_probability = probabilities[0][1]

    # Return the results as a dictionary
    result = {
        "url": userInput,
        "prediction": classification,
        "phishing_probability": float(phishing_probability),
        "legitimate_probability": float(legitimate_probability)
    }
    return result

if __name__ == "__main__":
    userInput = input("Enter a URL: ")
    print(predict_url(userInput))