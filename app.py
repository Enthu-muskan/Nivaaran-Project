from flask import Flask, render_template, request, redirect, url_for
import joblib
import os

app = Flask(__name__)

# --- AI MODEL LOADING ---
# Ensure you have run your training script first to create these files
MODEL_PATH = 'nivaran_model.pkl'
VECTORIZER_PATH = 'vectorizer.pkl'

if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
else:
    model = None
    vectorizer = None
    print("WARNING: Model files not found. Please run your training script first.")

# Temporary storage for grievances (In production, use MySQL)
grievances_list = []

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/submit', methods=['POST'])
def submit():
    complaint_text = request.form.get('complaint')
    
    if not complaint_text:
        return redirect(url_for('index'))

    # AI LOGIC: Predict Priority
    if model and vectorizer:
        transformed_text = vectorizer.transform([complaint_text])
        prediction = model.predict(transformed_text)[0] # Returns 'High', 'Medium', or 'Low'
    else:
        prediction = "Pending AI Analysis"

    # Save to our local list
    grievances_list.append({
        'text': complaint_text,
        'priority': prediction
    })
    
    return redirect(url_for('dashboard'))

@app.route('/dashboard')
def dashboard():
    # Sort: Show 'High' priority at the top
    sorted_grievances = sorted(grievances_list, key=lambda x: x['priority'] == 'High', reverse=True)
    return render_template('dashboard.html', complaints=sorted_grievances)

if __name__ == '__main__':
    app.run(debug=True)