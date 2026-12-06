import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

if __name__ == "__main__":
    df = pd.read_csv("Data/processed_dataset.csv")

    # Separate features and labels
    X = df.drop (columns= ["domain_name", "protocol","label"])
    Y = df["label"]

    # Split the dataset into 80%train and 20% test
    X_train, X_test, Y_train, Y_test = train_test_split(X,Y, test_size=0.2, random_state=42, stratify=Y) #statify ensures that the data sets are approximately the same proportions

    #Feature Scaling
    scaler = StandardScaler()

    #scaling trainig and testing data
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    #initializing logistic regression
    model = LogisticRegression(max_iter=1000)

    # Training the model
    model.fit(X_train_scaled,Y_train)
    
    # Generating predictions
    Y_pred = model.predict(X_test_scaled)

    # Generating classification probabilities
    Y_prob = model.predict_proba(X_test_scaled)
    
    #testing aswer 
    accuracy = accuracy_score(Y_test, Y_pred)

    precision = precision_score(Y_test, Y_pred, pos_label=0)
    recall = recall_score(Y_test, Y_pred, pos_label=0)
    f1 = f1_score(Y_test, Y_pred, pos_label=0)
    confusionMatrix = confusion_matrix(Y_test, Y_pred)

    # Display results for logistic regression
    print("\n--- Logistic Regression Results ---")
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1-score:", f1)
    print("Confusion Matrix:\n", confusionMatrix)  

    #Decision Tree
    tree_model = DecisionTreeClassifier(random_state=42)

    # Train the model
    tree_model.fit(X_train,Y_train)

    # Generate predictions
    tree_pred = tree_model.predict(X_test)

    # Generate prediction probabilities
    tree_prob = tree_model.predict_proba(X_test)

    # Calculate accuracy,precision,f1,and confusion matrix
    tree_acc = accuracy_score(Y_test, tree_pred)
    tree_prec = precision_score(Y_test, tree_pred, pos_label=0)
    tree_rec =  recall_score(Y_test, tree_pred, pos_label=0)
    tree_f1 = f1_score(Y_test, tree_pred, pos_label=0)
    tree_cMatrix =  confusion_matrix(Y_test, tree_pred)

    # calculate training accuracy for decision tree
    tree_train_pred = tree_model.predict(X_train)
    tree_train_acc = accuracy_score(Y_train, tree_train_pred)

    # Print results 
    print("\n--- Decision Tree Results ---")
    print("Accuracy:", tree_acc)
    print("Precision:", tree_prec)
    print("Recall:", tree_rec )
    print("F1-score:", tree_f1)
    print("Confusion Matrix:\n", tree_cMatrix)  
    print("Training Accuracy:", tree_train_acc)
    print("Testing Accuracy:", tree_acc)




