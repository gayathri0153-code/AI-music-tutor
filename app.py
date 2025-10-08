from flask import Flask, request, session, redirect, jsonify, render_template, send_from_directory
from flask_cors import CORS 
import pymysql
import os
import base64
import io
import traceback
import librosa
import numpy as np
import joblib
import subprocess
import re
import uuid
from pydub import AudioSegment
from pydub.utils import which
from utils.pitch_detection import extract_features, pitch_feedback
from utils.raga_classification import classify_raga

AudioSegment.converter = which("ffmpeg")

template_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'frontend', 'templates')
app = Flask(__name__, template_folder=template_path)
CORS(app)
app.secret_key = "4645276730ed05d31d7633d3d5ecabd1c1362b0b7e5f1bf575538eedcdb30383"  # Secure key

# Database connection
db = pymysql.connect(
    host="localhost",
    user="root",
    password="gayu0153",
    database="ai_music_tutor"
)
with open(os.path.join("C:/Users/Thabasvini/OneDrive/Desktop/project/backend/models/1best_raga_classifier.pkl"), "rb") as f:
    raga_model = joblib.load(f)
with open(os.path.join("C:/Users/Thabasvini/OneDrive/Desktop/project/backend/models/1label_encoder.pkl"), "rb") as f:
    label = joblib.load(f)
with open(os.path.join("C:/Users/Thabasvini/OneDrive/Desktop/project/backend/models/1scaler.pkl"), "rb") as f:
    scaler = joblib.load(f)

# Ensure required folders exist
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    
def convert_wav_to_mp3(wav_path):
    mp3_path = wav_path.replace(".wav", ".mp3")
    try:
        subprocess.run(['ffmpeg', '-y', '-i', wav_path, mp3_path], check=True)
        return mp3_path
    except subprocess.CalledProcessError as e:
        raise Exception(f"FFmpeg conversion failed: {e}")    

# --------------------- LOGIN SYSTEM ---------------------

@app.route('/', methods=['GET'])
def show_login_page():
    return render_template('login.html')

# API: Handle login request
@app.route('/login', methods=['POST'])
def login():
    username = request.form.get('username')
    password = request.form.get('password')

    cursor = db.cursor()
    cursor.execute("SELECT * FROM users WHERE username=%s AND password=%s", (username, password))
    user = cursor.fetchone()

    if user:
        session['username'] = username
        return redirect('/dashboard')  
    else:
        return render_template('login.html', error="Invalid login credentials, try again")  # Or redirect back with error
# Dashboard page
@app.route('/dashboard', methods=['GET'])
def dashboard():
         return render_template('dashboard.html')  

@app.route('/uploads/<path:filename>')
def serve_upload(filename):
    return send_from_directory('uploads', filename)       
# --------------------- SONG SELECTION FROM DATABASE ---------------------

@app.route('/songs', methods=['GET'])
def get_songs():
    """Fetch available songs from the database."""
    cursor = db.cursor()
    cursor.execute("SELECT name, file_path FROM songs")
    songs = cursor.fetchall()
    song_list = [{"name": song[0], "path": song[1]} for song in songs]
    return jsonify({"status": "success", "songs": song_list})

@app.route('/analyze', methods=['POST'])
def analyze_pitch_raga():
    try:
        data = request.get_json()
        print("🧪 Incoming /analyze JSON:", data)
        audio_base64 = data.get('audio')
        reference_song = data.get('selectedSong')

        if not audio_base64:
            return jsonify({
                "status": "error",
                "message": "No audio data received"
            }), 400

        if not reference_song:
            return jsonify({
                "status": "error",
                "message": "No reference song provided"
            }), 400

        print("🔔 /analyze endpoint hit")

        # Decode base64 audio and detect format
        header, encoded = audio_base64.split(",", 1)
        audio_bytes = base64.b64decode(encoded)

        match = re.search(r'data:audio/(\w+);base64', header)
        file_format = match.group(1) if match else 'webm'
        print(f"🔍 Detected audio format: {file_format}")

        # Save uploaded audio to temporary file
        unique_id = uuid.uuid4().hex
        input_filename = f"{UPLOAD_FOLDER}/input_{unique_id}.{file_format}"
        output_filename = f"{UPLOAD_FOLDER}/converted_{unique_id}.wav"

        with open(input_filename, "wb") as f:
            f.write(audio_bytes)
        print(f"📥 Raw audio saved as {input_filename}")

        # Convert to WAV format
        audio = AudioSegment.from_file(input_filename, format=file_format)
        audio.export(output_filename, format="wav")
        print(f"🔁 Audio converted and saved as {output_filename}")

        features, avg_pitch, pitch_values = extract_features(output_filename)
        predicted_raga = classify_raga(features)

        print(f"🎼 Average pitch: {avg_pitch}")
        print(f"🎶 Predicted Raga: {predicted_raga}")

        # Compare with expected raga
        expected_raga = expected_raga(reference_song)
        raga_feedback = "Raga is correct!" if predicted_raga == expected_raga else "Raga mismatch."

        return jsonify({
            "status": "success",
            "average_pitch": avg_pitch,
            "predicted_raga": predicted_raga,
            "expected_raga": expected_raga,
            "pitch_feedback": pitch_feedback,
            "raga_feedback": raga_feedback
        })

    except Exception as e:
        print("❌ Exception occurred during analysis:")
        traceback.print_exc()
        return jsonify({
            "status": "error",
            "message": str(e)
        })

# --------------------- END SESSION WITH FEEDBACK ---------------------
@app.route('/end_session')
def end_session():
    """End the session and provide positive feedback."""
    feedback_messages = [
        "YOUR PERFORMANCE WAS GOOD",
        "YOUR PERFORMANCE HAS IMPROVED",
        "WELL DONE! KEEP PRACTICING",
        "YOU'RE MAKING GREAT PROGRESS!"
    ]
    session.pop('username', None)
    return jsonify({
        "status": "success",
        "message": f"{np.random.choice(feedback_messages)}. That's all for today's session, thank you!",
        "redirect": "/"
    })

if __name__ == '__main__':
    app.run(debug=True) 

