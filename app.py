from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

app = Flask(__name__)

# Load the Model
MODEL_PATH = 'grey_market_model.pkl'
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
else:
    print("Error: Model file not found. Please move 'grey_market_model.pkl' to this folder.")
    model = None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return "Model not loaded.", 500

    # 1. Get Data from Form
    form_data = request.form
    
    # Create DataFrame from input (Exact schema as training)
    data = {
        'transaction_date': [form_data['transaction_date']],
        'customer_age': [int(form_data['customer_age'])],
        'customer_location': [form_data['customer_location']],
        'quantity': [int(form_data['quantity'])],
        'unit_price': [float(form_data['unit_price'])],
        'total_amount': [float(form_data['total_amount'])],
        'payment_method': [form_data['payment_method']],
        'shipping_speed': [form_data['shipping_speed']],
        'customer_history_orders': [int(form_data['customer_history_orders'])],
        'discount_applied': [1 if 'discount_applied' in form_data else 0],
        'discount_percentage': [float(form_data['discount_percentage'])],
        'shipping_cost': [float(form_data['shipping_cost'])],
        'delivery_time_days': [int(form_data['delivery_time_days'])],
        'refund_requested': [1 if 'refund_requested' in form_data else 0],
        'velocity_flag': [1 if 'velocity_flag' in form_data else 0],
        'geolocation_mismatch': [1 if 'geolocation_mismatch' in form_data else 0],
        'device_fingerprint_new': [1 if 'device_fingerprint_new' in form_data else 0]
    }
    
    df = pd.DataFrame(data)

    # 2. Feature Engineering (MUST MATCH TRAINING EXACTLY)
    try:
        # Date Features
        df['transaction_date'] = pd.to_datetime(df['transaction_date'])
        df['transaction_hour'] = df['transaction_date'].dt.hour
        df['transaction_day_of_week'] = df['transaction_date'].dt.dayofweek
        df = df.drop(columns=['transaction_date'])

        # Interactions
        # Avoid division by zero
        df['price_per_item'] = df['total_amount'] / df['quantity'].replace(0, 1)
        df['shipping_ratio'] = df['shipping_cost'] / df['total_amount'].replace(0, 1)

        # Booleans are already handled as 1/0 in the dictionary creation above
        
    except Exception as e:
        return f"Error in processing: {str(e)}", 400

    # 3. Predict
    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]

    # Format result
    result_text = "SUSPICIOUS / GREY MARKET" if prediction == 1 else "LEGITIMATE TRANSACTION"
    risk_score = round(probability * 100, 2)
    alert_class = "danger" if prediction == 1 else "success"

    return render_template('result.html', result=result_text, score=risk_score, alert_class=alert_class)

if __name__ == '__main__':
    app.run(debug=True, port=5000)