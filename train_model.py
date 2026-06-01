import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import joblib

# Load Dataset
data = pd.read_csv("gender_dataset.csv")

# Features and Target
X = data["Name"]
y = data["Gender"]

# ML Pipeline
model = Pipeline([
    ('vectorizer', CountVectorizer(analyzer='char')),
    ('classifier', MultinomialNB())
])

# Train Model
model.fit(X, y)

# Save Model
joblib.dump(model, "model.pkl")

print("Model Trained Successfully!")
