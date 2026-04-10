import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
import joblib

# 1. Load the new dataset
df = pd.read_csv('complaints_data.csv')

# 2. Build the Pipeline
vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(df['text'])
y = df['priority']

# 3. Train and Save
model = RandomForestClassifier(n_estimators=100)
model.fit(X, y)

joblib.dump(model, 'nivaran_model.pkl')
joblib.dump(vectorizer, 'vectorizer.pkl')
print("AI Model Trained with New Dataset!")