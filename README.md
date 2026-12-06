# PhishGuard — Machine Learning URL Detector

PhishGuard is a machine learning-powered web application designed to identify potentially phishing URLs by analyzing their structural and lexical characteristics. The application uses an optimized Random Forest classifier to generate real-time predictions through an interactive Streamlit dashboard.

## Features

- Real-time phishing URL classification.
- Automated URL feature extraction.
- Comparison of multiple machine learning algorithms.
- Hyperparameter optimization using RandomizedSearchCV.
- Feature importance analysis.
- Interactive cybersecurity dashboard.
- Estimated phishing and legitimate probabilities.
- Session-based scan history.
- Detailed URL feature breakdown.

## Extracted URL Features

| Feature | Description |
|---|---|
| URL Length | Total number of characters |
| Number of Digits | Number of numerical characters |
| Number of Hyphens | Number of hyphens |
| Number of Dots | Number of periods |
| Number of Subdomains | Number of extracted subdomains |
| HTTPS Usage | Whether the URL uses HTTPS |
| Suspicious Keywords | Number of distinct suspicious keywords detected |
| IP Address | Whether the hostname is an IP address |

## Model Performance

The models were trained and evaluated using an 80/20 stratified train-test split of 235,370 processed URL records.

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 94.52% | 97.39% | 89.56% | 93.31% |
| Decision Tree | 96.61% | 98.21% | 93.78% | 95.94% |
| Random Forest | 96.64% | 98.26% | 93.79% | 95.97% |
| Optimized Random Forest | **96.66%** | **98.25%** | **93.85%** | **96.00%** |

Precision, recall, and F1-score treat phishing as the positive class.

The optimized Random Forest was selected based on its F1-score and reduced number of trees compared to the baseline Random Forest.

These results represent performance on the original dataset's test split and have not yet been independently validated.

## Hyperparameter Optimization

The optimized Random Forest configuration:

| Parameter | Value |
|---|---|
| Number of estimators | 50 |
| Maximum depth | 20 |
| Minimum samples split | 10 |
| Minimum samples leaf | 4 |
| Class weight | None |
| Cross-validation folds | 3 |

## Dataset

The original dataset is the [PhiUSIIL Phishing URL Dataset](https://archive.ics.uci.edu/dataset/967/phiusil%2Bphishing%2Burl%2Bdataset), available through the UCI Machine Learning Repository.

- Original records: 235,795
- Processed records: 235,370
- Training records: 188,296
- Testing records: 47,074

Classification labels:

- `0` — Phishing
- `1` — Legitimate

## Installation and Usage

### Clone the repository

```bash
git clone https://github.com/Sharddha/PhishGuard.git
cd PhishGuard
```

### Install dependencies

```bash
pip install pandas numpy scikit-learn streamlit joblib tldextract
```

### Preprocess the dataset

```bash
python src/preprocess.py
```

### Train the model

```bash
python src/train_model.py
```

### Run a command-line prediction

```bash
python src/predict.py
```

### Launch the web application

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## Known Limitations

During real-world testing, a dataset bias was identified in which URLs without the `www` prefix were disproportionately classified as phishing.
