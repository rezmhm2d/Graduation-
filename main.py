import os
from flask import Flask, render_template, request, redirect, url_for, session, jsonify
from flask_sqlalchemy import SQLAlchemy
from flask_wtf.csrf import CSRFProtect
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from markupsafe import escape
from datetime import datetime
from PIL import Image
from transformers import pipeline, AutoProcessor, AutoModelForImageTextToText, AutoModelForCausalLM, AutoTokenizer
import secrets  
import torch
import re
import speech_recognition as sr
import threading

app = Flask(__name__)
MODEL_NAME = "Qwen/Qwen2-1.5B-Instruct"
print("Loading model... this may take a while on first run")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
model.eval() 
app.secret_key = os.environ.get('SECRET_KEY', secrets.token_hex(32))
app.config['SECRET_KEY'] = app.secret_key
app.config['SESSION_COOKIE_SECURE'] = False  # Set to True only with HTTPS
app.config['SESSION_COOKIE_HTTPONLY'] = True
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'
app.config['PERMANENT_SESSION_LIFETIME'] = 1800
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

# CSRF Protection
csrf = CSRFProtect(app)

# Upload Configuration
app.config['UPLOAD_FOLDER'] = os.path.join(os.getcwd(), 'uploads')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'pdf'}
MAX_FILE_SIZE = 5 * 1024 * 1024
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

def allowed_file(filename):
    """Validate file extension"""
    if not filename or '.' not in filename:
        return False
    ext = filename.rsplit('.', 1)[1].lower()
    return ext in ALLOWED_EXTENSIONS

def validate_file_size(file):
    """Validate file size"""
    try:
        file.seek(0, os.SEEK_END)
        size = file.tell()
        file.seek(0)
        return size <= MAX_FILE_SIZE
    except Exception:
        return False

def validate_email(email):
    """Validate email format"""
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return re.match(pattern, email) is not None

# Speech Recognition Function (from speech.py)
def speech(language="id"):
    """
    Speech recognition function
    language="id" for Indonesian, "en" for English
    """
    mic = sr.Microphone()
    recog = sr.Recognizer()
    
    try:
        with mic as audio_file:
            recog.adjust_for_ambient_noise(audio_file)
            audio = recog.listen(audio_file)
            return recog.recognize_google(audio, language=language)
    except sr.UnknownValueError:
        return "Could not understand audio"
    except sr.RequestError as e:
        return f"Error: {str(e)}"
    except Exception as e:
        return f"Error: {str(e)}"

# Global recording state
recording_state = {'recording': False, 'stop_func': None, 'mic': None, 'recog': None}

# SQLite Database Setup

app = Flask(__name__)
MODEL_NAME = "Qwen/Qwen2-1.5B-Instruct"
print("Loading model... this may take a while on first run")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
model.eval() 
app.secret_key = os.environ.get('SECRET_KEY', secrets.token_hex(32))
app.config['SECRET_KEY'] = app.secret_key
app.config['SESSION_COOKIE_SECURE'] = False  # Set to True only with HTTPS
app.config['SESSION_COOKIE_HTTPONLY'] = True
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'
app.config['PERMANENT_SESSION_LIFETIME'] = 1800
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

# CSRF Protection
csrf = CSRFProtect(app)

# Upload Configuration
app.config['UPLOAD_FOLDER'] = os.path.join(os.getcwd(), 'uploads')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'pdf'}
MAX_FILE_SIZE = 5 * 1024 * 1024
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

def allowed_file(filename):
    """Validate file extension"""
    if not filename or '.' not in filename:
        return False
    ext = filename.rsplit('.', 1)[1].lower()
    return ext in ALLOWED_EXTENSIONS

def validate_file_size(file):
    """Validate file size"""
    try:
        file.seek(0, os.SEEK_END)
        size = file.tell()
        file.seek(0)
        return size <= MAX_FILE_SIZE
    except Exception:
        return False

def validate_email(email):
    """Validate email format"""
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return re.match(pattern, email) is not None

# Speech Recognition Function (from speech.py)
def speech(language="id"):
    """
    Speech recognition function
    language="id" for Indonesian, "en" for English
    """
    mic = sr.Microphone()
    recog = sr.Recognizer()
    
    try:
        with mic as audio_file:
            recog.adjust_for_ambient_noise(audio_file)
            audio = recog.listen(audio_file)
            return recog.recognize_google(audio, language=language)
    except sr.UnknownValueError:
        return "Could not understand audio"
    except sr.RequestError as e:
        return f"Error: {str(e)}"
    except Exception as e:
        return f"Error: {str(e)}"

# SQLite Database Setup
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///form.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['SQLALCHEMY_ENGINE_OPTIONS'] = {
    'connect_args': {'check_same_thread': False}
}
db = SQLAlchemy(app)

# Database Model
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    login = db.Column(db.String(120), nullable=False, unique=True, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    created_at = db.Column(db.DateTime, default=db.func.current_timestamp())

    def __init__(self, login, password_hash):
        self.login = login
        self.password_hash = password_hash

    def __repr__(self):
        return f'<User {self.id}>'

class Card(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(120), nullable=False, index=True)
    text = db.Column(db.Text, nullable=False)
    name = db.Column(db.String(50), nullable=True)
    attachment = db.Column(db.String(255), nullable=True)
    created_at = db.Column(db.DateTime, default=db.func.current_timestamp())
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    user = db.relationship('User', backref=db.backref('cards', lazy=True))
    def __init__(self, email, text, attachment=None):
        self.email = email
        self.text = text
        self.attachment = attachment

    def __repr__(self):
        return f'<Card {self.id}>'

# Membuat Tabel
with app.app_context():
    try:
        db.create_all()
    except Exception as e:
        print(f"Database initialization error: {e}")

recorded_texts = []

@app.route('/', methods=['GET', 'POST'])
def login(): 
    error = ''
    if request.method == 'POST':
        form_login = request.form['email']
        form_password = request.form['password']
        if form_login == 'admin' and form_password == 'password':
            session['logged_in'] = True
            return redirect(url_for('apps'))

        user = User.query.filter_by(login=form_login).first()
        if user and check_password_hash(user.password_hash, form_password):
            session['user_id'] = user.id
            return redirect(url_for('apps'))

        error = 'Invalid credentials. Please try again.'
    
    return render_template('login.html', error=error)

@app.route("/reg", methods=['GET', 'POST'])
def reg():
    if request.method == 'POST':
        login= request.form['email']
        password = request.form['password']
        if len(password) < 8:
            error = 'Password must be at least 8 characters long.'
            return render_template('registration.html', error=error)
        elif not any(c.isupper() for c in password):
            error = 'Password must contain at least one uppercase letter.'
            return render_template('registration.html', error=error)
        elif not any(c.islower() for c in password):
            error = 'Password must contain at least one lowercase letter.'
            return render_template('registration.html', error=error)
        elif not any(c.isdigit() for c in password):
            error = 'Password must contain at least one digit.'
            return render_template('registration.html', error=error)
        elif not any(c in '!@#$%^&*()_+-=[]{}|;:,.<>?' for c in password):
            error = 'Password must contain at least one special character.'
            return render_template('registration.html', error=error)
        
        hashed_pw = generate_password_hash(password)
        user = User(login=login, password_hash=hashed_pw)
        db.session.add(user)
        db.session.commit()
        return redirect('/')


    else :
        return render_template('registration.html')
        
@app.route('/apps', methods=['GET', 'POST'])
def apps():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    hasil_teks = None
    text = ''

    if request.method == 'POST':
        action = request.form.get('action', 'analyze')

        if action == 'record':
            if not recording_state['recording']:
                # Start recording
                try:
                    recording_state['mic'] = sr.Microphone()
                    recording_state['recog'] = sr.Recognizer()
                    
                    def callback(recognizer, audio):
                        try:
                            text_result = recognizer.recognize_google(audio, language="id")
                            recorded_texts.append(text_result)
                        except sr.UnknownValueError:
                            recorded_texts.append("Could not understand audio")
                        except Exception as e:
                            recorded_texts.append(f"Error: {str(e)}")
                        finally:
                            recording_state['recording'] = False
                    
                    recording_state['recog'].adjust_for_ambient_noise(recording_state['mic'])
                    stop_func = recording_state['recog'].listen_in_background(recording_state['mic'], callback)
                    recording_state['recording'] = True
                    recording_state['stop_func'] = stop_func
                    
                    combined_text = " ".join(recorded_texts)
                    return render_template('apps.html', text=combined_text, recording=True)
                except Exception as e:
                    return render_template('apps.html', text="Error starting recording", recording=False)
            else:
                # Stop recording
                if recording_state['stop_func']:
                    recording_state['stop_func']()
                recording_state['recording'] = False
                combined_text = " ".join(recorded_texts)
                return render_template('apps.html', text=combined_text, recording=False)

        prompt_user = request.form.get('prompt')
        text = prompt_user or ''

        if prompt_user:
            input_ids = tokenizer.encode(prompt_user + tokenizer.eos_token, return_tensors="pt").to(device)

            with torch.no_grad():
                outputs = model.generate(
                    input_ids,
                    max_length=512,
                    pad_token_id=tokenizer.eos_token_id,
                    do_sample=True,
                    top_k=40,
                    top_p=0.90,
                    temperature=0.7,
                )

            generated_sequence = outputs[0]
            reply_tokens = generated_sequence[input_ids.shape[-1]:]
            hasil_teks = tokenizer.decode(reply_tokens, skip_special_tokens=True)

            if not hasil_teks.strip():
                hasil_teks = "Sorry, I couldn't generate a reply."

    combined_text = " ".join(recorded_texts) if recorded_texts else ''
    return render_template('apps.html', text=combined_text, hasil_teks=hasil_teks, recording=recording_state['recording'])

if __name__ == '__main__':
    app.run(debug=False)