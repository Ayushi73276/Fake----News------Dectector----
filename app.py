import streamlit as st
import joblib

st.set_page_config(page_title="AI Fake News Detector", page_icon="📰", layout="centered")

# Model aur Vectorizer load karna
model = joblib.load('model/fake_news_model.pkl')
vectorizer = joblib.load('model/vectorizer.pkl')

st.title("📰 AI Fake News Detector")
st.write("Paste any news headline or article below to verify its authenticity using Machine Learning (NLP).")

news_input = st.text_area("Enter News Text / Headline:", height=150, placeholder="e.g., ISRO successfully launches new satellite...")

if st.button("Verify News 🔍"):
    if news_input.strip() == "":
        st.warning("Please enter some news text first!")
    else:
        transformed_text = vectorizer.transform([news_input])
        prediction = model.predict(transformed_text)[0]
        
        st.divider()
        if prediction == 'REAL':
            st.success("✅ **LIKELY REAL NEWS:** This text matches credible news patterns.")
        else:
            st.error("🚨 **FAKE NEWS ALERT:** This text shows strong signs of misinformation or clickbait!")