from flask import Flask, render_template, url_for, request, redirect, session, jsonify
import sqlite3
import numpy as np
import pandas as pd
from sklearn import metrics 
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble._gb_losses import BinomialDeviance, MultinomialDeviance, LOSS_FUNCTIONS
import inspect
import warnings
import pickle
import os
import hashlib
from datetime import datetime
import uuid
import requests
from feature import FeatureExtraction

warnings.filterwarnings('ignore')

# Load ML model
file = open("model/model.pkl","rb")
gbc = pickle.load(file)
file.close()

# The pickle was created with scikit-learn 1.0.1. In scikit-learn >= 1.1 the
# internal loss object was renamed from `loss_` to `_loss`, so a model pickled
# with an older version has no `_loss` and `predict()` raises
# AttributeError: 'GradientBoostingClassifier' object has no attribute '_loss'.
# Rebuild it from the stored `loss` / `classes_` parameters when missing.
if isinstance(gbc, GradientBoostingClassifier) and not hasattr(gbc, "_loss"):
    if gbc.loss in ("deviance", "log_loss"):
        loss_class = (MultinomialDeviance if len(gbc.classes_) > 2
                      else BinomialDeviance)
    else:
        loss_class = LOSS_FUNCTIONS[gbc.loss]
    if len(inspect.signature(loss_class.__init__).parameters) > 1:
        gbc._loss = loss_class(gbc.n_classes_)
    else:
        gbc._loss = loss_class()

app = Flask(__name__)
app.secret_key = 'your_secret_key_here'

# Database initialization
def init_db():
    connection = sqlite3.connect('user_data.db')
    cursor = connection.cursor()
    
    # Users table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            password TEXT NOT NULL,
            mobile TEXT,
            email TEXT UNIQUE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    # Login attempts table for biotrapping
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS login_attempts(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT,
            password TEXT,
            ip_address TEXT,
            user_agent TEXT,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            is_legitimate BOOLEAN DEFAULT FALSE,
            is_biotrapped BOOLEAN DEFAULT FALSE
        )
    """)
    
    # Phishing detection history
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS phishing_detections(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            url TEXT,
            result TEXT,
            confidence REAL,
            user_id INTEGER,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    """)
    
    # User files table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS user_files(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            filename TEXT,
            filepath TEXT,
            upload_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            file_size INTEGER,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    """)
    
    # Insert some sample users for testing
    try:
        cursor.execute("INSERT OR IGNORE INTO users (name, password, mobile, email) VALUES (?, ?, ?, ?)", 
                      ('admin', hash_password('admin123'), '1234567890', 'admin@example.com'))
        cursor.execute("INSERT OR IGNORE INTO users (name, password, mobile, email) VALUES (?, ?, ?, ?)", 
                      ('john', hash_password('password123'), '0987654321', 'john@example.com'))
        connection.commit()
    except:
        pass
    
    connection.close()

init_db()

# Helper functions
def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def log_login_attempt(username, password, ip_address, user_agent, is_legitimate=False, is_biotrapped=False):
    connection = sqlite3.connect('user_data.db')
    cursor = connection.cursor()
    
    cursor.execute("""
        INSERT INTO login_attempts (username, password, ip_address, user_agent, is_legitimate, is_biotrapped)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (username, password, ip_address, user_agent, is_legitimate, is_biotrapped))
    
    connection.commit()
    connection.close()

def get_client_info():
    ip_address = request.environ.get('HTTP_X_FORWARDED_FOR', request.remote_addr)
    user_agent = request.headers.get('User-Agent')
    return ip_address, user_agent

def get_system_stats():
    connection = sqlite3.connect('user_data.db')
    cursor = connection.cursor()
    
    # Total users
    cursor.execute("SELECT COUNT(*) FROM users")
    total_users = cursor.fetchone()[0]
    
    # Total detections
    cursor.execute("SELECT COUNT(*) FROM phishing_detections")
    total_detections = cursor.fetchone()[0]
    
    # Suspicious attempts
    cursor.execute("SELECT COUNT(*) FROM login_attempts WHERE is_legitimate = FALSE")
    suspicious_attempts = cursor.fetchone()[0]
    
    # Safe URLs detected
    cursor.execute("SELECT COUNT(*) FROM phishing_detections WHERE result = 'Safe'")
    safe_urls = cursor.fetchone()[0]
    
    connection.close()
    
    return {
        'total_users': total_users,
        'total_detections': total_detections,
        'suspicious_attempts': suspicious_attempts,
        'safe_urls': safe_urls
    }

def get_user_files(user_id):
    connection = sqlite3.connect('user_data.db')
    cursor = connection.cursor()
    
    cursor.execute("""
        SELECT id, filename, file_size, upload_date 
        FROM user_files 
        WHERE user_id = ? 
        ORDER BY upload_date DESC
    """, (user_id,))
    
    files = cursor.fetchall()
    connection.close()
    return files

# Routes
@app.route('/')
def index():
    stats = get_system_stats()
    return render_template('index.html', stats=stats)

@app.route('/home')
def home():
    if 'user_id' not in session:
        return redirect('/')
    
    connection = sqlite3.connect('user_data.db')
    cursor = connection.cursor()
    
    # Get recent login attempts
    cursor.execute("""
        SELECT username, ip_address, user_agent, timestamp, is_biotrapped
        FROM login_attempts 
        WHERE is_legitimate = FALSE
        ORDER BY timestamp DESC
        LIMIT 10
    """)
    suspicious_logins = cursor.fetchall()
    
    # Get phishing detection history
    cursor.execute("""
        SELECT url, result, confidence, timestamp 
        FROM phishing_detections 
        WHERE user_id = ?
        ORDER BY timestamp DESC
        LIMIT 10
    """, (session['user_id'],))
    detection_history = cursor.fetchall()
    
    # Get user files
    user_files = get_user_files(session['user_id'])
    
    connection.close()
    
    return render_template('home.html', 
                          suspicious_logins=suspicious_logins, 
                          detection_history=detection_history,
                          user_files=user_files,
                          username=session['name'])

@app.route('/biotrapped_dashboard')
def biotrapped_dashboard():
    if 'biotrapped_user' not in session:
        return redirect('/')
    
    # Get fake user files for biotrapped user
    fake_files = [
        (1, "company_financial_report.pdf", 2450000, "2023-10-15 14:30:00"),
        (2, "employee_salaries.xlsx", 890000, "2023-10-14 11:20:00"),
        (3, "project_roadmap.docx", 1200000, "2023-10-13 09:45:00"),
        (4, "security_protocols.txt", 56000, "2023-10-12 16:15:00"),
        (5, "client_database_backup.zip", 45000000, "2023-10-11 13:00:00")
    ]
    
    # Get client info for logging
    ip_address, user_agent = get_client_info()
    print(f"BIOTRAPPED ACCESS: User '{session['biotrapped_user']}' from IP {ip_address}")
    
    return render_template('biotrapped_dashboard.html', 
                         username=session['biotrapped_user'],
                         user_files=fake_files)

@app.route('/comparison')
def comparison():
    return render_template('comparison.html')

@app.route('/userlog', methods=['GET', 'POST'])
def userlog():
    if request.method == 'POST':
        connection = sqlite3.connect('user_data.db')
        cursor = connection.cursor()

        name = request.form['name']
        password = request.form['password']
        hashed_password = hash_password(password)
        
        ip_address, user_agent = get_client_info()

        print(f"Login attempt: username='{name}', password='{password}'")

        # First check for exact match (legitimate user)
        cursor.execute("SELECT id, name, password FROM users WHERE name = ? AND password = ?", (name, hashed_password))
        exact_match = cursor.fetchone()

        if exact_match:
            # Legitimate login
            session['user_id'] = exact_match[0]
            session['name'] = exact_match[1]
            log_login_attempt(name, "******", ip_address, user_agent, is_legitimate=True)
            connection.close()
            print(f"Legitimate login: {name}")
            return redirect('/home')

        # Check if username exists but password is wrong
        cursor.execute("SELECT id FROM users WHERE name = ?", (name,))
        user_exists = cursor.fetchone()
        
        if user_exists:
            # Username exists but password is wrong - BIOTRAP!
            log_login_attempt(name, password, ip_address, user_agent, is_legitimate=False, is_biotrapped=True)
            session['biotrapped_user'] = name
            session['biotrapped'] = True
            connection.close()
            print(f"Biotrapped login attempt: {name} with wrong password")
            return redirect('/biotrapped_dashboard')
        else:
            # Completely wrong credentials - show fake login again
            log_login_attempt(name, password, ip_address, user_agent, is_legitimate=False)
            connection.close()
            print(f"Failed login attempt: {name} (user not found)")
            return render_template('fake_login.html', 
                                 msg='Invalid credentials. Please try again.',
                                 original_page='index')

    return render_template('index.html')

@app.route('/userreg', methods=['GET', 'POST'])
def userreg():
    if request.method == 'POST':
        connection = sqlite3.connect('user_data.db')
        cursor = connection.cursor()

        name = request.form['name']
        password = hash_password(request.form['password'])
        mobile = request.form['phone']
        email = request.form['email']
        
        try:
            cursor.execute("INSERT INTO users (name, password, mobile, email) VALUES (?, ?, ?, ?)", 
                          (name, password, mobile, email))
            connection.commit()
            connection.close()
            return render_template('index.html', msg='Successfully Registered')
        except sqlite3.IntegrityError:
            connection.close()
            return render_template('index.html', msg='Email already exists. Please use a different email.')

    return render_template('index.html')

@app.route('/IDS', methods=['GET', 'POST'])
def IDS():
    if request.method == 'POST':
        # Check if user is biotrapped - if so, don't analyze URLs
        if 'biotrapped_user' in session:
            print(f"BIOTRAPPED: URL analysis attempt blocked for user {session['biotrapped_user']}")
            return render_template("ml.html", 
                                xx=-1, 
                                blocked=True,
                                message="URL analysis feature is temporarily unavailable. Please try again later.")
        
        if 'user_id' not in session:
            return redirect('/')
            
        url = request.form['Link']
        print(f"Analyzing URL: {url}")
        
        # Check if URL is safe before redirecting
        obj = FeatureExtraction(url)
        x = np.array(obj.getFeaturesList()).reshape(1,30) 
        
        # Get feature details for display
        feature_names = [
            "Using IP Address", "Long URL", "Short URL Service", "Symbol @ in URL",
            "Redirecting with //", "Prefix/Suffix in Domain", "Subdomains Count",
            "HTTPS in Domain", "Domain Registration Length", "Favicon from Domain",
            "Non-Standard Port", "HTTPS Token in URL", "Request URL from Other Domains",
            "Anchor URL from Other Domains", "Links in Script Tags", "Server Form Handler",
            "Info Email in URL", "Abnormal URL", "Website Forwarding", "Status Bar Customization",
            "Disable Right Click", "Using Pop-up Window", "IFrame Redirection", "Age of Domain",
            "DNS Record", "Website Traffic", "PageRank", "Google Index", "Links Pointing to Page",
            "Statistical Report"
        ]
        
        feature_values = obj.getFeaturesList()
        feature_details = []
        
        for i, (name, value) in enumerate(zip(feature_names, feature_values)):
            feature_details.append({
                'name': name,
                'value': 'Yes' if value == 1 else 'No',
                'safe': value == 0  # Assuming 0 is safe, 1 is suspicious
            })

        y_pred = gbc.predict(x)[0]
        y_pro_phishing = gbc.predict_proba(x)[0,0]
        y_pro_non_phishing = gbc.predict_proba(x)[0,1]
        
        # Save detection result only for legitimate users
        if 'user_id' in session:
            connection = sqlite3.connect('user_data.db')
            cursor = connection.cursor()
            
            result = "Safe" if y_pro_non_phishing > 0.5 else "Suspicious"
            cursor.execute("""
                INSERT INTO phishing_detections (url, result, confidence, user_id)
                VALUES (?, ?, ?, ?)
            """, (url, result, y_pro_non_phishing, session['user_id']))
            
            connection.commit()
            connection.close()
        
        pred = "It is {0:.2f} % safe to use".format(y_pro_non_phishing*100)
        
        # If suspicious, don't allow redirect
        if y_pro_non_phishing < 0.5:
            return render_template('ml.html', 
                                 xx=round(y_pro_non_phishing, 2), 
                                 url=url, 
                                 pred=pred, 
                                 feature_details=feature_details,
                                 safe_to_visit=False)
        else:
            return render_template('ml.html', 
                                 xx=round(y_pro_non_phishing, 2), 
                                 url=url, 
                                 pred=pred, 
                                 feature_details=feature_details,
                                 safe_to_visit=True)
    
    return render_template("ml.html", xx=-1)

@app.route('/upload_file', methods=['POST'])
def upload_file():
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file selected'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    # In a real application, you would save the file
    # For demo purposes, we'll just log it
    print(f"File upload attempted: {file.filename} by user {session['user_id']}")
    
    return jsonify({'success': True, 'message': 'File uploaded successfully'})

@app.route('/download_file/<int:file_id>')
def download_file(file_id):
    if 'user_id' not in session:
        return redirect('/')
    
    # In a real application, you would serve the file
    # For demo purposes, we'll just log it
    print(f"File download attempted: {file_id} by user {session['user_id']}")
    
    return jsonify({'success': True, 'message': 'File download initiated'})

@app.route('/biotrapped_upload', methods=['POST'])
def biotrapped_upload():
    if 'biotrapped_user' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    
    # Log the upload attempt but don't actually process it
    print(f"BIOTRAPPED: Upload attempt by {session['biotrapped_user']}")
    
    return jsonify({
        'error': 'Upload failed: System maintenance in progress. Please try again later.'
    }), 503

@app.route('/biotrapped_download/<int:file_id>')
def biotrapped_download(file_id):
    if 'biotrapped_user' not in session:
        return redirect('/')
    
    # Log the download attempt but don't actually serve the file
    print(f"BIOTRAPPED: Download attempt for file {file_id} by {session['biotrapped_user']}")
    
    return jsonify({
        'error': 'Download failed: File temporarily unavailable. Please contact system administrator.'
    }), 503

@app.route('/redirect-to-url', methods=['POST'])
def redirect_to_url():
    if 'user_id' not in session:
        return redirect('/')
        
    url = request.form['url']
    return redirect(url)

@app.route('/threat-intel')
def threat_intel():
    if 'user_id' not in session:
        return redirect('/')
    
    connection = sqlite3.connect('user_data.db')
    cursor = connection.cursor()
    
    # Get threat statistics
    cursor.execute("""
        SELECT result, COUNT(*) 
        FROM phishing_detections 
        GROUP BY result
    """)
    threat_stats = cursor.fetchall()
    
    # Get top suspicious domains
    cursor.execute("""
        SELECT url, COUNT(*) as attempts 
        FROM phishing_detections 
        WHERE result = 'Suspicious' 
        GROUP BY url 
        ORDER BY attempts DESC 
        LIMIT 10
    """)
    top_threats = cursor.fetchall()
    
    connection.close()
    
    return render_template('threat_intel.html', 
                         threat_stats=threat_stats,
                         top_threats=top_threats)

@app.route('/api/stats')
def api_stats():
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    
    stats = get_system_stats()
    return jsonify(stats)

@app.route('/logout')
def logout():
    session.clear()
    return redirect('/')

@app.route('/biotrapped_logout')
def biotrapped_logout():
    session.clear()
    return redirect('/')

# Debug route to see all users
@app.route('/debug/users')
def debug_users():
    connection = sqlite3.connect('user_data.db')
    cursor = connection.cursor()
    cursor.execute("SELECT name, password FROM users")
    users = cursor.fetchall()
    connection.close()
    return jsonify(users)

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)