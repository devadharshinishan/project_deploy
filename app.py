import streamlit as st
import pickle

# Load model
model = pickle.load(open("rf_model.pkl", "rb"))
vectorizer = pickle.load(open("tfidf.pkl", "rb"))

st.set_page_config(page_title="Fake Job Detector")

st.title("💼 Fake Job Detection System")
st.write("Enter job details below:")

user_input = st.text_area("Job Description")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter job description")
    else:
        data = vectorizer.transform([user_input])
        prediction = model.predict(data)

        if prediction[0] == 1:
            st.error("🚨 Fake Job Posting")
        else:
            st.success("✅ Real Job Posting")