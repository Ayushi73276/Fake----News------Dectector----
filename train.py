import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
import joblib
import os

# Sample training dataset (Real vs Fake news patterns)
data = {
    'text': [
        "Government announces new tax benefits for middle-class families in the annual budget.",
        "ISRO successfully launches new communication satellite into orbit from Sriharikota.",
        "Reserve Bank of India keeps repo rate unchanged to control inflation.",
        "Scientists discover new species of deep-sea fish in the Indian Ocean.",
        "Ministry of Education introduces new coding curriculum for high school students.",
        "SHOCKING: Drinking hot lemon water cures all types of cancer in 24 hours!",
        "Aliens spotted landing near Taj Mahal last night, government hiding the truth!",
        "WhatsApp will start charging 500 rupees per month from tomorrow, forward to 10 people!",
        "NASA confirms Earth will go completely dark for 6 days next month due to solar storm.",
        "Free laptops being distributed to all citizens by clicking this secret link immediately!"
    ],
    'label': [
        'REAL', 'REAL', 'REAL', 'REAL', 'REAL',
        'FAKE', 'FAKE', 'FAKE', 'FAKE', 'FAKE'
    ]
}

df = pd.DataFrame(data)

# Text ko numbers (TF-IDF features) mein convert karna
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
X = vectorizer.fit_transform(df['text'])
y = df['label']

# Model train karna
model = PassiveAggressiveClassifier(max_iter=50)
model.fit(X, y)

# Model aur Vectorizer dono save karna
os.makedirs('model', exist_ok=True)
joblib.dump(model, 'model/fake_news_model.pkl')
joblib.dump(vectorizer, 'model/vectorizer.pkl')

print("NLP Model & Vectorizer saved successfully in model/ folder!")