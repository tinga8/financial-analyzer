import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
    model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
    return tokenizer, model

tokenizer, model = load_model()

st.title("📊 Financial News Sentiment Analyzer")
st.write("Analyze financial headlines safely and instantly for free.")

user_input = st.text_area("Paste financial headline here:", "Company profits doubled this quarter.")

if st.button("Analyze Sentiment"):
    if user_input.strip() != "":
        inputs = tokenizer(user_input, padding=True, truncation=True, return_tensors='pt')
        outputs = model(**inputs)
        predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
        
        labels = ['Positive 📈', 'Negative 📉', 'Neutral 😐']
        for i in range(3):
            st.write(f"**{labels[i]}**: {float(predictions[0][i]) * 100:.2f}%")
