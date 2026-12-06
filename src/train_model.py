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
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import make_scorer
import joblib
import os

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

    # Random Forest
    forest_model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    # Train the model
    forest_model.fit(X_train,Y_train)

    # Generate predictions
    forest_pred = forest_model.predict(X_test)

    # Generate prediction probabilities
    forest_prob = forest_model.predict_proba(X_test)


    # Calculate evaluation metrics
    forest_acc = accuracy_score(Y_test, forest_pred)
    forest_prec = precision_score(Y_test, forest_pred, pos_label=0)
    forest_rec =  recall_score(Y_test, forest_pred, pos_label=0)
    forest_f1 = f1_score(Y_test, forest_pred, pos_label=0)
    forest_cMatrix =  confusion_matrix(Y_test, forest_pred)
    forest_train_pred = forest_model.predict(X_train)
    forest_train_acc = accuracy_score(Y_train, forest_train_pred)

    # Display results
    print("\n--- Random Forest Results ---")
    print("Accuracy:", forest_acc)
    print("Precision:", forest_prec)
    print("Recall:", forest_rec )
    print("F1-score:", forest_f1)
    print("Confusion Matrix:\n", forest_cMatrix)  
    print("Training Accuracy:", forest_train_acc)
    print("Testing Accuracy:", forest_acc)
    
    #Model optimization
    param_grid = {
        "n_estimators": [50, 100, 200],
        "max_depth": [10, 20, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "class_weight": [None, "balanced"]
    }
    phishing_scorer = make_scorer(f1_score, pos_label=0)
    random_search = RandomizedSearchCV(
        estimator=RandomForestClassifier(
            random_state=42,
            n_jobs=1
        ),
        param_distributions=param_grid,
        n_iter=10,
        scoring=phishing_scorer,
        cv=3,
        random_state=42,
        n_jobs=-1,
        verbose=2
    )
    random_search.fit(X_train, Y_train)
    print("Best Parameters:", random_search.best_params_)
    print("Best Validation F1:", random_search.best_score_)

    best_model = random_search.best_estimator_

    # Generate optimized model predictions
    optimize_pred = best_model.predict(X_test)

    # Generate prediction probabilities
    optimize_prob = best_model.predict_proba(X_test)

    # Calculate accuracy
    optimize_acc = accuracy_score(Y_test, optimize_pred)
    optimize_prec = precision_score(Y_test, optimize_pred, pos_label=0)
    optimize_rec =  recall_score(Y_test, optimize_pred, pos_label=0)
    optimize_f1 = f1_score(Y_test, optimize_pred, pos_label=0)
    optimize_cMatrix =  confusion_matrix(Y_test, optimize_pred)
    optimize_train_pred = best_model.predict(X_train)
    optimize_train_acc = accuracy_score(Y_train, optimize_train_pred)

    # Display results
    print("\n--- Optimized Random Forest Results ---")
    print("Accuracy:", optimize_acc)
    print("Precision:", optimize_prec)
    print("Recall:", optimize_rec )
    print("F1-score:", optimize_f1)
    print("Confusion Matrix:\n", optimize_cMatrix)  
    print("Training Accuracy:", optimize_train_acc)
    print("Testing Accuracy:", optimize_acc)
    # Feature importance
    feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": best_model.feature_importances_
       })

    # Sort features from most to least important
    feature_importance = feature_importance.sort_values(
        by="Importance",
        ascending=False
    )

    print("\n--- Feature Importance ---")
    print(feature_importance)

    # Create models directory
    os.makedirs("models", exist_ok=True)

    # Save trained model
    joblib.dump(best_model, "models/phishing_model.joblib")

    print("Model successfully saved.")

    loaded_model = joblib.load("models/phishing_model.joblib")

    print(loaded_model.predict(X_test.iloc[:5]))
    print(best_model.predict(X_test.iloc[:5]))