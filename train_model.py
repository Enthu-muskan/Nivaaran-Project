import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
import joblib

# 1. Expanded Dataset for better testing
data = {
    'text': [
        'Massive water pipe burst on MG Road, flooding everywhere',
        'Street light not working in sector 4',
        'Garbage pile up near the local park smells bad',
        'Dangerous pothole on the highway causing accidents',
        'Request to plant more trees in the colony',
        'Major fire hazard due to loose electrical wires'
    ],
    'priority': ['High', 'Low', 'Medium', 'High', 'Low', 'High']
}
df = pd.DataFrame(data)

# 2. Build the Pipeline
vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(df['text'])
y = df['priority']

# 3. Train and Save
model = RandomForestClassifier(n_estimators=100)
model.fit(X, y)

joblib.dump(model, 'nivaran_model.pkl')
joblib.dump(vectorizer, 'vectorizer.pkl')
print("AI Model Trained Successfully! Files created: nivaran_model.pkl, vectorizer.pkl")