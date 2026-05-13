"""
Cyber Hacking Breach Detection System
Flask Application with TF-IDF + Random Forest
"""

import os
import pickle
import sqlite3
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, session, flash
from werkzeug.utils import secure_filename
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from flask_bcrypt import Bcrypt

app = Flask(__name__, template_folder='templates')
app.secret_key = 'cyber_security_breach_detection_key_2024'

# Configuration
UPLOAD_FOLDER = 'uploads'
MODEL_FOLDER = 'app/models'
DATABASE = 'users.db'
ALLOWED_EXTENSIONS = {'csv'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MODEL_FOLDER'] = MODEL_FOLDER

# Create necessary directories
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(MODEL_FOLDER, exist_ok=True)

# Initialize Bcrypt
bcrypt = Bcrypt(app)

# Database initialization
def init_db():
    """Initialize SQLite database for user authentication"""
    conn = sqlite3.connect(DATABASE)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  username TEXT UNIQUE NOT NULL,
                  email TEXT UNIQUE NOT NULL,
                  password TEXT NOT NULL)''')
    conn.commit()
    conn.close()

init_db()

def allowed_file(filename):
    """Check if file extension is allowed."""
    if not filename or '.' not in filename:
        return False
    return filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_db_connection():
    """Get database connection"""
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn

# ==================== ROUTES ====================

@app.route('/')
def index():
    """Home page"""
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    """Login page"""
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        conn = get_db_connection()
        user = conn.execute('SELECT * FROM users WHERE username = ?', (username,)).fetchone()
        conn.close()
        
        if user and bcrypt.check_password_hash(user['password'], password):
            session['user_id'] = user['id']
            session['username'] = user['username']
            flash('Login successful!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password', 'danger')
    
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    """Registration page"""
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        confirm_password = request.form['confirm_password']
        
        if password != confirm_password:
            flash('Passwords do not match', 'danger')
            return redirect(url_for('register'))
        
        hashed_password = bcrypt.generate_password_hash(password).decode('utf-8')
        
        try:
            conn = get_db_connection()
            conn.execute('INSERT INTO users (username, email, password) VALUES (?, ?, ?)',
                        (username, email, hashed_password))
            conn.commit()
            conn.close()
            flash('Registration successful! Please login.', 'success')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('Username or email already exists', 'danger')
    
    return render_template('register.html')

@app.route('/logout')
def logout():
    """Logout user"""
    session.clear()
    flash('You have been logged out', 'info')
    return redirect(url_for('login'))

@app.route('/dashboard')
def dashboard():
    """Dashboard page"""
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    # Check if model exists
    model_exists = os.path.exists(os.path.join(MODEL_FOLDER, 'model.pkl'))
    vectorizer_exists = os.path.exists(os.path.join(MODEL_FOLDER, 'vectorizer.pkl'))
    dataset_exists = os.path.exists(os.path.join(UPLOAD_FOLDER, 'dataset.csv'))
    
    return render_template('dashboard.html', 
                         model_exists=model_exists and vectorizer_exists,
                         dataset_exists=dataset_exists)

@app.route('/upload', methods=['GET', 'POST'])
def upload():
    """Upload dataset page"""
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file selected', 'danger')
            return redirect(url_for('upload'))
        
        file = request.files['file']
        
        if file.filename == '':
            flash('No file selected', 'danger')
            return redirect(url_for('upload'))
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], 'dataset.csv')
            file.save(filepath)
            
            # Validate dataset
            try:
                df = pd.read_csv(filepath)
                if 'url' not in df.columns or 'label' not in df.columns:
                    flash('CSV must have "url" and "label" columns', 'danger')
                    os.remove(filepath)
                    return redirect(url_for('upload'))
                
                flash(f'Dataset uploaded successfully! {len(df)} URLs found.', 'success')
                return redirect(url_for('train'))
            except Exception as e:
                flash(f'Error reading CSV file: {str(e)}', 'danger')
                return redirect(url_for('upload'))
        else:
            flash('Invalid file format. Please upload a CSV file.', 'danger')
    
    return render_template('upload.html')

@app.route('/train', methods=['GET', 'POST'])
def train():
    """Train model page"""
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    dataset_path = os.path.join(UPLOAD_FOLDER, 'dataset.csv')
    
    if not os.path.exists(dataset_path):
        flash('No dataset found. Please upload a dataset first.', 'warning')
        return redirect(url_for('upload'))
    
    if request.method == 'POST':
        try:
            # Load dataset
            df = pd.read_csv(dataset_path)
            
            # Prepare data
            X = df['url'].fillna('')
            y = df['label'].fillna('bad')
            
            # Convert labels to binary (robust mapping)
            def to_label_binary(v):
                s = str(v).strip().lower()
                safe_tokens = {
                    'good', 'safe', 'benign', '0', 'clean'
                }
                phishing_tokens = {
                    'bad', 'phishing', 'malicious', '1', 'dirty'
                }
                if s in phishing_tokens:
                    return 1
                if s in safe_tokens:
                    return 0
                # Fallback: treat unknowns as phishing to be conservative
                return 1

            y = y.apply(to_label_binary)

            # Ensure we have both classes after conversion (otherwise training can crash/degenerate)
            class_counts = y.value_counts().to_dict()
            if len(class_counts) < 2:
                flash(f'Not enough class variety in labels. Counts: {class_counts}', 'danger')
                return redirect(url_for('train'))

            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            
            # TF-IDF Vectorization
            vectorizer = TfidfVectorizer(max_features=5000)
            X_train_tfidf = vectorizer.fit_transform(X_train)
            X_test_tfidf = vectorizer.transform(X_test)
            
            # Train Random Forest
            model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            model.fit(X_train_tfidf, y_train)
            
            # Predictions
            y_pred = model.predict(X_test_tfidf)
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            cm = confusion_matrix(y_test, y_pred)
            
            # Save model and vectorizer
            model_path = os.path.join(MODEL_FOLDER, 'model.pkl')
            vectorizer_path = os.path.join(MODEL_FOLDER, 'vectorizer.pkl')
            
            with open(model_path, 'wb') as f:
                pickle.dump(model, f)
            with open(vectorizer_path, 'wb') as f:
                pickle.dump(vectorizer, f)
            
            # Store metrics in session for display
            session['accuracy'] = float(accuracy)
            session['confusion_matrix'] = cm.tolist()
            session['train_samples'] = len(X_train)
            session['test_samples'] = len(X_test)
            
            flash(f'Model trained successfully! Accuracy: {accuracy:.2%}', 'success')
            return redirect(url_for('performance'))
            
        except Exception as e:
            flash(f'Error training model: {str(e)}', 'danger')
    
    return render_template('train.html')

@app.route('/performance')
def performance():
    """Display model performance"""
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    if 'accuracy' not in session:
        flash('No model trained yet', 'warning')
        return redirect(url_for('dashboard'))
    
    accuracy = session.get('accuracy')
    cm = session.get('confusion_matrix', [[0, 0], [0, 0]])
    train_samples = session.get('train_samples', 0)
    test_samples = session.get('test_samples', 0)
    
    return render_template('performance.html',
                         accuracy=accuracy,
                         confusion_matrix=cm,
                         train_samples=train_samples,
                         test_samples=test_samples)

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    """Predict URL page"""
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    model_path = os.path.join(MODEL_FOLDER, 'model.pkl')
    vectorizer_path = os.path.join(MODEL_FOLDER, 'vectorizer.pkl')
    
    if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
        flash('No trained model found. Please train the model first.', 'warning')
        return redirect(url_for('dashboard'))
    
    if request.method == 'POST':
        url = request.form['url'].strip()
        
        if not url:
            flash('Please enter a URL', 'danger')
            return redirect(url_for('predict'))
        
        try:
            # Load model and vectorizer
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            with open(vectorizer_path, 'rb') as f:
                vectorizer = pickle.load(f)
            
            # Transform URL
            url_tfidf = vectorizer.transform([url])
            
            # Predict
            prediction = model.predict(url_tfidf)[0]
            
            # Store result in session
            session['last_url'] = url
            session['last_prediction'] = 'Phishing Website' if prediction == 1 else 'Safe Website'
            session['last_confidence'] = max(model.predict_proba(url_tfidf)[0]) * 100
            
            return redirect(url_for('result'))
            
        except Exception as e:
            flash(f'Error making prediction: {str(e)}', 'danger')
    
    return render_template('predict.html')

@app.route('/result')
def result():
    """Display prediction result"""
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    url = session.get('last_url', 'Unknown')
    prediction = session.get('last_prediction', 'Unknown')
    confidence = session.get('last_confidence', 0)
    
    return render_template('result.html',
                         url=url,
                         prediction=prediction,
                         confidence=confidence)

if __name__ == '__main__':
    app.run(debug=True)