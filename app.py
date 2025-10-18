import streamlit as st
from src.predict import predict_sentiment
from PIL import Image

# ----------------------------
# Page configuration
# ----------------------------
st.set_page_config(
    page_title="Sentiment Analysis App",
    page_icon="📝",
    layout="centered",
    initial_sidebar_state="expanded"
)

# ----------------------------
# Sidebar
# ----------------------------
st.sidebar.title("Options")
st.sidebar.markdown("""
This app predicts whether a given text is **Positive 😃** or **Negative 😞**.
- Enter text in the main panel
- Select the model
- Click 'Predict'
""")
model_choice = st.sidebar.radio("Choose Model", ["Logistic Regression", "Random Forest"])

# ----------------------------
# Main UI
# ----------------------------
st.title("📝 Sentiment Analysis App")
st.markdown("Enter a tweet, review, or comment below to see the sentiment prediction:")

# Text input
user_input = st.text_area("Your Text Here", "", height=150)

# Predict button
if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter some text to predict!")
    else:
        sentiment = predict_sentiment(user_input, model_choice)
        st.success(f"Predicted Sentiment: **{sentiment}**")

        # Optional: add emoji animation for fun
        if sentiment == "Positive 😃":
            st.balloons()
        else:
            st.snow()
            
# ----------------------------
# Footer
# ----------------------------
st.markdown("---")
st.markdown("Built with ❤️ using **Python, Streamlit, scikit-learn, and TF-IDF**")
