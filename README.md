# Cyber Hacking Breach Detection System

A web-based phishing website detection system using Flask and Machine Learning (TF-IDF + Random Forest).

## Features

- **User Authentication**: Login/Register system with SQLite database
- **Dataset Upload**: Upload CSV files containing website URLs and labels
- **Machine Learning**: TF-IDF Vectorization + Random Forest Classifier
- **URL Prediction**: Check if a website is safe or phishing
- **Performance Metrics**: Display accuracy and confusion matrix

## Tech Stack

- **Backend**: Flask (Python)
- **Database**: SQLite
- **ML**: Scikit-learn (TF-IDF + Random Forest)
- **Frontend**: HTML + Bootstrap 5
- **Authentication**: Flask-Bcrypt

## Project Structure

```
Cyber security breaches/
├── app.py                 # Main Flask application
├── app/
│   ├── templates/         # HTML templates
│   │   ├── base.html
│   │   ├── login.html
│   │   ├── register.html
│   │   ├── dashboard.html
│   │   ├── upload.html
│   │   ├── train.html
│   │   ├── predict.html
│   │   ├── result.html
│   │   └── performance.html
│   ├── static/
│   │   ├── css/
│   │   └── js/
│   └── models/            # Saved ML models
├── uploads/               # Uploaded datasets
├── sample_dataset.csv     # Sample dataset
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Installation

1. Create a virtual environment:
```bash
python -m venv venv
```

2. Activate the virtual environment:
```bash
# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

1. Run the application:
```bash
python app.py
```

2. Open your browser and navigate to:
```
http://127.0.0.1:5000
```

3. Register a new account and login

4. Upload a dataset (CSV with "url" and "label" columns)

5. Train the model

6. Start predicting URLs

## CSV Format

Your dataset should be a CSV file with two columns:
- `url`: The website URL
- `label`: Classification (good/safe for safe, bad/phishing/malicious for phishing)

Example:
```csv
url,label
https://google.com,good
https://suspicious-site.com,bad
https://phishing-test.com,phishing
```

## Model Details

- **Vectorizer**: TF-IDF (Term Frequency-Inverse Document Frequency)
- **Classifier**: Random Forest (100 estimators)
- **Train/Test Split**: 80% / 20%
- **Max Features**: 5000

## License

This project is for educational purposes.