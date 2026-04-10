from flask import Flask, render_template, request, redirect, url_for
import joblib
import os

app = Flask(__name__)

# --- Load AI Models ---
MODEL_PATH = 'nivaran_model.pkl'
VECTORIZER_PATH = 'vectorizer.pkl'

if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
else:
    model = None
    vectorizer = None
    print("Warning: Model files not found. Run train_model.py first!")

# --- Temporary Storage (Resets when app restarts) ---
grievances_list = []

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/submit', methods=['POST'])
def submit():
    complaint_text = request.form.get('complaint')
    
    if complaint_text and model and vectorizer:
        # AI Logic: Predict Priority based on keywords
        transformed_text = vectorizer.transform([complaint_text])
        prediction = model.predict(transformed_text)[0]
        
        grievances_list.append({
            'text': complaint_text,
            'priority': prediction
        })
    
    return redirect(url_for('dashboard'))

@app.route('/dashboard')
def dashboard():
    # We only need to send the list of grievances now
    return render_template('dashboard.html', complaints=grievances_list)
if __name__ == '__main__':
    app.run(debug=True)