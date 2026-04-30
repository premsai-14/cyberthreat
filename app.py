import os
import pickle
import random
import time
import threading
import json
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime

import torch
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, session
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from model import *
# For Twilio SMS
try:
    from twilio.rest import Client
    TWILIO_AVAILABLE = True
except ImportError:
    print("Twilio not installed. Install with: pip install twilio")
    TWILIO_AVAILABLE = False

# Import model class from your code
from model import ClassificationModel

# Initialize Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Initialize database
db = SQLAlchemy(app)

# Initialize login manager
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# Global variables for detection system
detection_running = False
detection_thread = None
blocked_ips = set()
sample_data = None
current_packet = None
model = None
preprocessor = None
attack_mapping = None
device = None
feature_size = None

# Email configuration
EMAIL_HOST = 'smtp.gmail.com'
EMAIL_PORT = 587
EMAIL_USER = 'ayushtiwari.creatorslab@gmail.com'
  # Replace with your email
EMAIL_PASSWORD = 'tecx bcym vxdz dtni'  # Replace with your app password

# Twilio configuration
TWILIO_ACCOUNT_SID = 'AC8f7a11772cacb02764e1d0f64a98a5fa'  # Replace with your Twilio SID
TWILIO_AUTH_TOKEN = '39b628ecdb0d6966588edc7a12e8467d'  # Replace with your Twilio token
TWILIO_PHONE_NUMBER = '+18204449652'  # Replace with your Twilio phone number

## User model for database
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    email = db.Column(db.String(150), unique=True, nullable=False)
    phone = db.Column(db.String(20), nullable=False)
    password_hash = db.Column(db.String(150), nullable=False)

    def __repr__(self):
        return f'<User {self.username}>'

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# Load the model, preprocessor and sample data
def load_model_and_data():
    global model, enhanced_agent, dqn_agent, preprocessor, attack_mapping, device, sample_data, feature_size
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load sample data from sample.csv
    sample_data_path = "sampled.csv"
    if os.path.exists(sample_data_path):
        sample_data = pd.read_csv(sample_data_path)
        print(f"Sample data loaded: {len(sample_data)} records")
    else:
        print(f"Error: Sample data file not found at {sample_data_path}")
        raise FileNotFoundError(f"Required file sampled.csv not found")
    
    # Load preprocessor
    preprocessor_path = "data_preprocessors.pkl"
    if os.path.exists(preprocessor_path):
        with open(preprocessor_path, "rb") as f:
            preprocessor_data = pickle.load(f)
            preprocessor = preprocessor_data['scaler']
            attack_encoder = preprocessor_data['attack_encoder']
            attack_mapping = preprocessor_data['attack_mapping']
        print("Preprocessor loaded successfully")
    else:
        print(f"Error: Preprocessor file not found at {preprocessor_path}")
        # Create simple mapping for demo purposes if preprocessor not available
        attack_mapping = {
            0: "Normal",
            1: "DoS",
            2: "Exploits",
            3: "Reconnaissance", 
            4: "Fuzzers",
            5: "Analysis",
            6: "Backdoor", 
            7: "Shellcode",
            8: "Worms",
            9: "Generic"
        }
    
    # Get feature size from sample data
    if sample_data is not None:
        # Get feature columns (all except label and attack_cat)
        feature_columns = [col for col in sample_data.columns if col not in ['label', 'attack_cat']]
        feature_size = len(feature_columns)
    else:
        feature_size = 43  # Default from your original code
    
    print(f"Feature size: {feature_size}")
    
    # Load model
    model_path = "best_model.pth"
    if os.path.exists(model_path):
        # Initialize the model architecture
        num_classes = len(attack_mapping) if attack_mapping else 10
        
        # Create base model
        model = ClassificationModel(feature_size, 128, num_classes).to(device)
        
        # Load the trained weights
        try:
            checkpoint = torch.load(model_path, map_location=device)
            
            # Check if it's a state_dict only or full checkpoint
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
                print("Model loaded from checkpoint dictionary")
            else:
                model.load_state_dict(checkpoint)
                print("Model loaded from state_dict directly")
                
            model.eval()
            print("Model loaded successfully")
            
            # Create enhanced agent using the loaded model
            enhanced_agent = EnhancedClassificationAgent(
                feature_size=feature_size,
                num_classes=num_classes,
                pretrained_model=model
            )
            
            # Create DQN agent using the loaded model
            dqn_agent = ImprovedDQNAgent(
                feature_size=feature_size,
                num_actions=num_classes,
                pretrained_model=model
            )
            
        except Exception as e:
            print(f"Error loading model: {e}")
            model = ClassificationModel(feature_size, 128, num_classes).to(device)
            print("Using untrained model as fallback")
    else:
        print(f"Error: Model file not found at {model_path}")
        # Create untrained model for demo purposes
        num_classes = len(attack_mapping) if attack_mapping else 10
        model = ClassificationModel(feature_size, 128, num_classes).to(device)
        print("Using untrained model")

# Preprocess a single network packet for prediction
def preprocess_packet(packet_data):
    """
    Preprocess a single network packet for model input
    
    Args:
        packet_data: Pandas Series containing packet features
        
    Returns:
        Torch tensor ready for model input
    """
    # Handle categorical features similar to your original code
    # This is a simplified version - adjust based on your actual preprocessing
    packet_copy = packet_data.copy()
    
    # Get feature columns (all except label and attack_cat)
    feature_columns = [col for col in packet_copy.index if col not in ['label', 'attack_cat']]
    feature_data = packet_copy[feature_columns]
    
    # Convert objects to numeric
    for i, val in enumerate(feature_data):
        if isinstance(val, str):
            try:
                feature_data.iloc[i] = float(hash(val) % 1000) / 1000  # Simple hashing for categorical
            except:
                feature_data.iloc[i] = 0.0
    
    # Convert to numpy and ensure float32 type
    feature_array = np.array(feature_data, dtype=np.float32)
    
    # Apply the scaler if available
    if preprocessor is not None:
        try:
            # Reshape for scaler (expects 2D array)
            reshaped_array = feature_array.reshape(1, -1)
            feature_array = preprocessor.transform(reshaped_array)[0]
        except Exception as e:
            print(f"Error applying scaler: {e}")
            # If scaling fails, normalize manually between 0-1
            feature_array = feature_array / (np.max(np.abs(feature_array)) + 1e-10)
    
    return torch.tensor(feature_array, dtype=torch.float32)

# Make a prediction with the model
def predict_packet(packet_features):
    """
    Make prediction on a packet using the loaded model or agent
    
    Args:
        packet_features: Preprocessed packet features as torch tensor
        
    Returns:
        Prediction dictionary and attack ID
    """
    global model, enhanced_agent, dqn_agent, attack_mapping
    
    # Debug output - check what models are available
    print(f"Debug - Available models: Base model: {model is not None}, "
          f"Enhanced agent: {enhanced_agent is not None}, "
          f"DQN agent: {dqn_agent is not None}")
    
    # Debug output - check attack mapping
    print(f"Debug - Attack mapping: {attack_mapping}")
    
    # Select which model to use for prediction
    agent_to_use = None
    if enhanced_agent is not None:
        agent_to_use = enhanced_agent
        print("Using enhanced agent for prediction")
    elif dqn_agent is not None:
        agent_to_use = dqn_agent
        print("Using DQN agent for prediction")
    else:
        print("Using base model for prediction")
    
    if agent_to_use is not None:
        # Use the agent's predict method
        packet_tensor = packet_features.to(device)
        prediction = agent_to_use.predict(packet_tensor.unsqueeze(0))
        attack_id = prediction.item() if isinstance(prediction, torch.Tensor) else prediction[0]
        print(f"Agent prediction: attack_id = {attack_id}")
    elif model is not None:
        # Use the base model directly
        model.eval()
        with torch.no_grad():
            packet_tensor = packet_features.to(device)
            output = model(packet_tensor.unsqueeze(0))
            
            # Debug - print raw model output
            print(f"Raw model output: {output}")
            print(f"Output shape: {output.shape}")
            
            # Get predicted class
            _, predicted = torch.max(output, 1)
            attack_id = predicted.item()
            print(f"Base model prediction: attack_id = {attack_id}")
            
            # Calculate confidence using softmax
            probabilities = torch.nn.functional.softmax(output, dim=1)[0]
            confidence = probabilities[attack_id].item() * 100
            
            # Debug - print all class probabilities
            for i, prob in enumerate(probabilities):
                attack_name = attack_mapping.get(i, f"Unknown-{i}")
                print(f"  Class {i} ({attack_name}): {prob.item()*100:.2f}%")
    else:
        return {"error": "No model loaded"}, -1
    
    # Map the attack ID to category name
    attack_name = attack_mapping.get(attack_id, "Unknown")
    
    # Determine if it's an attack (assuming 0 is Normal)
    is_attack = attack_id != 0
    
    # For demo purposes, generate a confidence score if using agent without confidence
    if agent_to_use is not None and not 'confidence' in locals():
        confidence = random.uniform(70, 99) if is_attack else random.uniform(30, 90)
    
    prediction_result = {
        "attack_id": attack_id,
        "attack_name": attack_name,
        "confidence": confidence,
        "is_attack": is_attack
    }
    
    print(f"Final prediction: {prediction_result}")
    return prediction_result, attack_id


def send_email_alert(attack_info, ip_address, user):
    try:
        message = MIMEMultipart()
        message['From'] = EMAIL_USER
        message['To'] = user.email
        message['Subject'] = f"ALERT: Network Intrusion Detected - {attack_info['attack_name']}"
        
        body = f"""
        <html>
        <body>
            <h2>Network Intrusion Alert</h2>
            <p>The system has detected a potential network intrusion:</p>
            <ul>
                <li><strong>Attack Type:</strong> {attack_info['attack_name']}</li>
                <li><strong>Confidence:</strong> {attack_info['confidence']:.2f}%</li>
                <li><strong>Source IP:</strong> {ip_address}</li>
                <li><strong>Time Detected:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</li>
            </ul>
            <p>The source IP has been temporarily blocked.</p>
            <p>This is an automated message. Please do not reply.</p>
        </body>
        </html>
        """
        
        message.attach(MIMEText(body, 'html'))
        
        with smtplib.SMTP(EMAIL_HOST, EMAIL_PORT) as server:
            server.starttls()
            server.login(EMAIL_USER, EMAIL_PASSWORD)
            server.send_message(message)
        
        print(f"Email alert sent to {user.email}")
        return True
    except Exception as e:
        print(f"Error sending email alert: {e}")
        return False

def send_sms_alert(attack_info, ip_address, user):
    if not TWILIO_AVAILABLE:
        print("Twilio not available, skipping SMS alert")
        return False
    
    try:
        client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
        
        message = client.messages.create(
            body=f"ALERT: Network intrusion detected! Attack: {attack_info['attack_name']} from IP: {ip_address} with {attack_info['confidence']:.2f}% confidence. IP has been blocked.",
            from_=TWILIO_PHONE_NUMBER,
            to=user.phone
        )
        
        print(f"SMS alert sent to {user.phone}")
        return True
    except Exception as e:
        print(f"Error sending SMS alert: {e}")
        return False
def send_direct_email_alert(attack_info, ip_address, recipient_email):
    try:
        message = MIMEMultipart()
        message['From'] = EMAIL_USER
        message['To'] = recipient_email
        message['Subject'] = f"ALERT: Network Intrusion Detected - {attack_info['attack_name']}"
        
        body = f"""
        <html>
        <body>
            <h2>Network Intrusion Alert</h2>
            <p>The system has detected a potential network intrusion:</p>
            <ul>
                <li><strong>Attack Type:</strong> {attack_info['attack_name']}</li>
                <li><strong>Confidence:</strong> {attack_info['confidence']:.2f}%</li>
                <li><strong>Source IP:</strong> {ip_address}</li>
                <li><strong>Time Detected:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</li>
            </ul>
            <p>The source IP has been temporarily blocked.</p>
            <p>This is an automated message. Please do not reply.</p>
        </body>
        </html>
        """
        
        message.attach(MIMEText(body, 'html'))
        
        with smtplib.SMTP(EMAIL_HOST, EMAIL_PORT) as server:
            server.starttls()
            server.login(EMAIL_USER, EMAIL_PASSWORD)
            server.send_message(message)
        
        print(f"Email alert sent to {recipient_email}")
        return True
    except Exception as e:
        print(f"Error sending email alert: {e}")
        return False

def send_direct_sms_alert(attack_info, ip_address, recipient_phone):
    if not TWILIO_AVAILABLE:
        print("Twilio not available, skipping SMS alert")
        return False
    
    try:
        client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
        
        message = client.messages.create(
            body=f"ALERT: Network intrusion detected! Attack: {attack_info['attack_name']} from IP: {ip_address} with {attack_info['confidence']:.2f}% confidence. IP has been blocked.",
            from_=TWILIO_PHONE_NUMBER,
            to=recipient_phone
        )
        
        print(f"SMS alert sent to {recipient_phone}")
        return True
    except Exception as e:
        print(f"Error sending SMS alert: {e}")
        return False
# Send SMS alert via Twilio

# Add this as a global variable at the top of your file
processed_packet_indices = set()

def detection_process():
    global detection_running, current_packet, blocked_ips, sample_data, processed_packet_indices
    current_packet = None
    if sample_data is None or len(sample_data) == 0:
        print("No sample data available for detection")
        detection_running = False
        return
    
    print("Starting single packet detection...")
    
    # Get all available indices that haven't been processed yet
    available_indices = [i for i in range(len(sample_data)) if i not in processed_packet_indices]
    
    # If all packets have been processed, reset the tracking
    if not available_indices:
        print("All packets have been processed. Resetting...")
        processed_packet_indices = set()
        available_indices = list(range(len(sample_data)))

    random.shuffle(available_indices)
    
    # Process just one packet
    if available_indices:

        idx = available_indices[0]
        processed_packet_indices.add(idx) 
        
        packet_data = sample_data.iloc[idx]
        current_packet = packet_data.to_dict()
        

        current_packet['packet_index'] = idx
        

        ip_address = current_packet.get('srcip', f"192.168.1.{random.randint(1, 255)}")
        current_packet['srcip'] = ip_address  # Ensure IP is always available
        
        # Preprocess packet
        try:
            packet_features = preprocess_packet(packet_data)
            
            # Make prediction
            prediction, attack_id = predict_packet(packet_features)
            
            # Add prediction to current packet info
            current_packet['prediction'] = prediction
            
            # If it's an attack (and not normal traffic), trigger alerts and block
            if prediction['is_attack'] and prediction['confidence'] > 70:  # Only alert for high confidence
                print(f"Attack detected: {prediction['attack_name']} with {prediction['confidence']:.2f}% confidence")
                
                # Add to blocked IPs
                blocked_ips.add(ip_address)
                
                # Use application context for database operations
                with app.app_context():
                    try:
                        # Get the user who started the detection
                        user = User.query.get(detection_user_id)
                        if user:
                            # Send email alert
                            email_sent = send_email_alert(prediction, ip_address,user)
                            
                            # Send SMS alert
                            sms_sent = send_sms_alert(prediction, ip_address,user)
                            
                            print(f"Alert status: Email: {email_sent}, SMS: {sms_sent}")
                    except Exception as e:
                        print(f"Error with database operations: {e}")
                
                # Add alert information to current packet
                current_packet['alert_info'] = {
                    'time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    'message': f"Attack detected! IP {ip_address} has been blocked. Alerts have been sent.",
                    'is_attack': True
                }
            else:
                # For normal traffic
                current_packet['alert_info'] = {
                    'time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    'message': f"Normal traffic detected from IP {ip_address}.",
                    'is_attack': False
                }
                
        except Exception as e:
            print(f"Error processing packet: {e}")
            current_packet['error'] = str(e)
    
    # Always stop after processing one packet
    print("Detection complete. Click 'Start' for the next packet.")
    detection_running = False
# Routes for the web application
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        phone = request.form.get('phone')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')
        
        # Validation
        if not all([username, email, phone, password, confirm_password]):
            flash('All fields are required', 'danger')
            return render_template('register.html')
        
        if password != confirm_password:
            flash('Passwords do not match', 'danger')
            return render_template('register.html')
        
        # Check if user already exists
        if User.query.filter_by(username=username).first():
            flash('Username already exists', 'danger')
            return render_template('register.html')
        
        if User.query.filter_by(email=email).first():
            flash('Email already registered', 'danger')
            return render_template('register.html')
        
        # Create new user
        new_user = User(
            username=username,
            email=email,
            phone=phone,
            password_hash=generate_password_hash(password)
        )
        
        # Add to database
        db.session.add(new_user)
        db.session.commit()
        
        flash('Registration successful! You can now log in.', 'success')
        return redirect(url_for('login'))
    
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        user = User.query.filter_by(username=username).first()
        
        if user and check_password_hash(user.password_hash, password):
            login_user(user)
            flash('Login successful!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password', 'danger')
    
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('You have been logged out', 'success')
    return redirect(url_for('login'))

@app.route('/dashboard')
@login_required
def dashboard():
    # Get blocked IPs count
    blocked_count = len(blocked_ips)
    
    return render_template('dashboard.html', 
                          blocked_count=blocked_count,
                          detection_running=detection_running)

@app.route('/detection')
@login_required
def detection():
    return render_template('detection.html', 
                          detection_running=detection_running,
                          blocked_ips=list(blocked_ips))

detection_user_id = None

@app.route('/api/start_detection', methods=['POST'])
@login_required
def start_detection():
    global detection_running, detection_thread, detection_user_id
    
    if not detection_running:
        # Store the current user's ID
        detection_user_id = current_user.id
        
        detection_running = True
        detection_thread = threading.Thread(target=detection_process)
        detection_thread.daemon = True
        detection_thread.start()
        return jsonify({'status': 'success', 'message': 'Detection started'})
    else:
        return jsonify({'status': 'error', 'message': 'Detection already running'})
@app.route('/api/stop_detection', methods=['POST'])
@login_required
def stop_detection():
    global detection_running
    
    if detection_running:
        detection_running = False
        # Wait for thread to finish
        if detection_thread and detection_thread.is_alive():
            detection_thread.join(timeout=5)
        return jsonify({'status': 'success', 'message': 'Detection stopped'})
    else:
        return jsonify({'status': 'error', 'message': 'Detection not running'})

@app.route('/api/current_packet')
@login_required
def get_current_packet():
    global current_packet
    
    if current_packet is None:
        return jsonify({'status': 'error', 'message': 'No packet data available'})
    
    return jsonify({
        'status': 'success',
        'packet': current_packet,
        'detection_running': detection_running,
        'blocked_ips': list(blocked_ips)
    })

@app.route('/api/clear_blocked')
@login_required
def clear_blocked():
    global blocked_ips
    
    blocked_ips.clear()
    return jsonify({'status': 'success', 'message': 'Blocked IPs cleared'})

@app.route('/api/model_info')
@login_required
def model_info():
    """Return information about the loaded model"""
    return jsonify({
        'status': 'success',
        'model_type': 'Enhanced RL Agent' if enhanced_agent else ('DQN Agent' if dqn_agent else 'Basic Classifier'),
        'feature_size': feature_size,
        'num_classes': len(attack_mapping) if attack_mapping else 'Unknown',
        'device': str(device),
        'attack_categories': attack_mapping
    })

# Error handlers
@app.errorhandler(404)
def page_not_found(e):
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_server_error(e):
    return render_template('500.html'), 500

# Initialize the application
def initialize_app():
    # Create database tables
    with app.app_context():
        db.create_all()
    
    # Load the model and sample data
    load_model_and_data()

# Run the application
if __name__ == '__main__':
    initialize_app()
    app.run(debug=True, host='0.0.0.0', port=5000)