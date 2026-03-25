from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

try:
    model         = joblib.load('model/placement_model.pkl')
    encoders      = joblib.load('model/encoders.pkl')
    feature_names = joblib.load('model/feature_names.pkl')
    print(" Model loaded successfully")
    print(" Features expected:", feature_names)
except Exception as e:
    print(" ERROR loading model:", e)
    model = None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        print(" Received data:", data)

        if model is None:
            return jsonify({'error': 'Model not loaded'}), 500

        # ── Only the columns your model was trained on ──
        raw = {
            'gender':         data.get('gender', 'M'),
            'ssc_p':          float(data.get('ssc_p', 60)),
            'hsc_p':          float(data.get('hsc_p', 60)),
            'degree_p':       float(data.get('degree_p', 60)),
            'degree_t':       data.get('degree_t', 'Sci&Tech'),
            'workex':         data.get('workex', 'No'),
            'etest_p':        float(data.get('etest_p', 60)),
            'specialisation': data.get('specialisation', 'Mkt&Fin'),
            'mba_p':          float(data.get('mba_p', 60)),
        }

        print(" Raw mapped data:", raw)

        # ── Encode categorical columns ──
        for col, le in encoders.items():
            if col in raw:
                val = str(raw[col])
                print(f"  Encoding '{col}': '{val}' — known: {list(le.classes_)}")
                if val in le.classes_:
                    raw[col] = le.transform([val])[0]
                else:
                    print(f"  ⚠️ '{val}' not in classes, using default")
                    raw[col] = le.transform([le.classes_[0]])[0]

        # ── Build feature vector in exact trained order ──
        features = pd.DataFrame([[raw[f] for f in feature_names]], columns=feature_names)
        print("✅ Feature vector:", features)

        probability = model.predict_proba(features)[0][1]
        prediction  = model.predict(features)[0]
        placed = prediction == 'Placed'

        result = {
            'probability': round(float(probability) * 100, 1),
            'placed':      placed,
            'verdict':     get_verdict(probability)
        }
        print(" Result:", result)
        return jsonify(result)

    except Exception as e:
        import traceback
        print(" ERROR in /predict:")
        traceback.print_exc()
        return jsonify({'error': str(e)}), 400

def get_verdict(prob):
    if prob >= 0.80: return 'Excellent Prospects'
    if prob >= 0.65: return 'Strong Candidate'
    if prob >= 0.50: return 'Moderate Chances'
    if prob >= 0.35: return 'Needs Improvement'
    return 'Low Chances'

if __name__ == '__main__':
    app.run(debug=True)