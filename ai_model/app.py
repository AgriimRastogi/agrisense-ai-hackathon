import joblib
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pandas as pd
import datetime
import os

print("✅ Starting Self-Contained AgriSense AI Server...")

# Initialize the Flask app and tell it where to find the website files
app = Flask(__name__, static_folder='../website', static_url_path='/')
CORS(app)

# --- AI Model Loading ---
try:
    # Build a robust path to the model file
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, 'weather_model.joblib')
    model_data = joblib.load(model_path)
    pipeline = model_data['pipeline']
    le = model_data['label_encoder']
    print(f"✅ Model loaded successfully from {model_path}")
except FileNotFoundError:
    print(f"❌ Error: weather_model.joblib not found in '{script_dir}'. Run the training script first.")
    pipeline = None
    le = None

# --- CSV Data Loading (for the 'Random' button) ---
try:
    # Build a robust path to the CSV file
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(script_dir, 'seattle-weather.csv')
    weather_df = pd.read_csv(csv_path)
    print(f"✅ Seattle weather CSV loaded for random examples from {csv_path}")
except FileNotFoundError:
    print(f"❌ Error: seattle-weather.csv not found in '{script_dir}'. The 'Random' button will not work.")
    weather_df = None

# --- API Endpoint for AI Prediction ---
@app.route('/predict', methods=['POST'])
def predict():
    if not pipeline or not le:
        return jsonify({'error': 'Model not loaded'}), 500
    
    data = request.get_json()
    print(f"📥 Received prediction request: {data}")

    try:
        # Create a DataFrame from the incoming data for the model
        features_df = pd.DataFrame([[
            float(data['precipitation']),
            float(data['temp_max']),
            float(data['temp_min']),
            float(data['wind']),
            datetime.datetime.now().month, # Use current month/day
            datetime.datetime.now().day
        ]], columns=['precipitation', 'temp_max', 'temp_min', 'wind', 'month', 'day'])
        
        prediction_encoded = pipeline.predict(features_df)
        prediction_weather = le.inverse_transform(prediction_encoded)
        
        response = {'prediction': prediction_weather[0]}
        print(f"✅ Prediction successful: {response}")
        return jsonify(response)

    except Exception as e:
        print(f"❌ Error during prediction: {e}")
        return jsonify({'error': str(e)}), 400

# --- API Endpoint for Random Weather Data ---
@app.route('/random-weather', methods=['GET'])
def random_weather():
    if weather_df is None:
        return jsonify({'error': 'CSV data not available for random examples'}), 500

    # Select one random row from the CSV data
    random_row = weather_df.sample(n=1).iloc[0]
    random_data = {
        'precipitation': random_row['precipitation'],
        'temp_max': random_row['temp_max'],
        'temp_min': random_row['temp_min'],
        'wind': random_row['wind']
    }
    print(f"🎲 Sending random weather data: {random_data}")
    return jsonify(random_data)

# --- Web Page Serving ---
@app.route('/')
def serve_index():
    print("🖥️  Serving website: index.html")
    # Tell the server to send the index.html file from the website folder
    return send_from_directory('../website', 'index.html')

# --- Main Execution ---
if __name__ == '__main__':
    print("🚀 Server is live! Open your browser to http://127.0.0.1:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)

