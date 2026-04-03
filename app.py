from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np
from datetime import datetime

app = Flask(__name__)

# Load the trained Model
try:
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
except Exception as e:
    print("Error loading model.pkl. Ensure it exists in the root directory.")
    model = None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    if not model:
        return jsonify({"error": "Model not loaded properly on the backend."}), 500

    try:
        data = request.json
        arrival = float(data.get('arrival', 0))
        commodity = data.get('commodity', 'tomato')

        # Date-based context generation
        now = datetime.now()
        day_number = now.day
        month = now.month

        # Feature formatting required by model [Day_Number, Arrival, Month]
        features = np.array([[day_number, arrival, month]])
        
        # Predict the numerical base price using the primary model
        base_price = model.predict(features)[0]
        
        # Apply controlled deterministic adjustments simulating realistic supply dynamics by crop type
        if commodity == 'onion':
            pred_price = (base_price * 0.9) - (arrival * 1.5)
        elif commodity == 'potato':
            pred_price = (base_price * 0.7) - (arrival * 0.3)
        elif commodity == 'carrot':
            pred_price = (base_price * 1.0) - (arrival * 1.5)
        elif commodity == 'cabbage':
            pred_price = (base_price * 0.6) - (arrival * 3)
        elif commodity == 'cauliflower':
            pred_price = (base_price * 0.8) - (arrival * 4)
        elif commodity == 'brinjal':
            pred_price = (base_price * 1.0) - (arrival * 1.2)
        elif commodity == 'green_chilli':
            pred_price = (base_price * 1.5) - (arrival * 5)
        elif commodity == 'capsicum':
            pred_price = (base_price * 1.3) - (arrival * 2)
        elif commodity == 'lady_finger':
            pred_price = (base_price * 1.4) - (arrival * 3)
        elif commodity == 'bitter_gourd':
            pred_price = (base_price * 0.8) - (arrival * 1.5)
        elif commodity == 'bottle_gourd':
            pred_price = (base_price * 0.5) - (arrival * 2)
        elif commodity == 'ridge_gourd':
            pred_price = (base_price * 0.9) - (arrival * 1.1)
        elif commodity == 'pumpkin':
            pred_price = (base_price * 0.4) - (arrival * 0.2)
        elif commodity == 'spinach':
            pred_price = (base_price * 1.5) - (arrival * 6)
        elif commodity == 'coriander':
            pred_price = (base_price * 2.0) - (arrival * 8)
        elif commodity == 'beans':
            pred_price = (base_price * 1.8) - (arrival * 2)
        elif commodity == 'peas':
            pred_price = (base_price * 2.0) - (arrival * 2)
        elif commodity == 'radish':
            pred_price = (base_price * 0.7) - (arrival * 3)
        elif commodity == 'beetroot':
            pred_price = (base_price * 0.9) - (arrival * 1)
        else: # tomato default
            pred_price = (base_price * 1.0) - (arrival * 0.8)

        # Safety rule: never negative
        pred_price = max(pred_price, 100.0)

        # Use fixed current_price = 2500 for testing
        current_price = 2500

        # Exact code logic requested
        if pred_price > current_price:
            trend = "increasing"
            decision = "HOLD"
        else:
            trend = "decreasing"
            decision = "SELL"
            
        return jsonify({
            "predicted_price": round(pred_price, 2),
            "trend": trend,
            "decision": decision
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, port=8000)
