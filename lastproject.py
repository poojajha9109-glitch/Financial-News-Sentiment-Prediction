import streamlit as st

import torch
import numpy as np
import plotly.express as px
import pandas as pd
train_df = pd.read_csv("sent_train.csv")
valid_df = pd.read_csv("sent_valid.csv")
st.write("### Training Data Preview",train_df.head())
st.write("### Validation Data Preview",valid_df.head())


# 1. Setup Page Configuration
st.set_page_config(page_title="FinMood: Financial Sentiment AI", page_icon="📈")

# 2. Define Custom Styling for a Professional Finance App
st.markdown("""
<style>
    .big-font { font-size:24px !important; font-weight: bold; color: #1E3A8A; }
    .sentiment-box { padding: 20px; border-radius: 10px; margin-bottom: 20px; color: white; font-weight: bold; text-align: center;}
    .bullish { background-color: #059669; }
    .bearish { background-color: #DC2626; }
    .neutral { background-color: #6B7280; color: #1F2937;}
</style>
""", unsafe_allow_html=True)

# 3. Cache the Model Loading (Crucial for Speed)
@st.cache_resource
def load_model():
    """Loads the fine-tuned FinBERT model and tokenizer."""
    model_name = "ProsusAI/finbert" # We use FinBERT as it's optimized for finance
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    return tokenizer, model

# Load the cached model



# 4. Define Inference Function

    """Predicts sentiment probabilities for a given text."""
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1).numpy()[0]
    return probabilities

# 5. Build the UI Structure
st.image("https://img.icons8.com/external-flaticons-lineal-color-flat-icons/64/000000/external-investor-stock-market-flaticons-lineal-color-flat-icons-2.png", width=60)
st.markdown('<p class="big-font">MarketMood: Financial News Sentiment Analysis</p>', unsafe_allow_html=True)
st.write("Analyze the market sentiment of tweets, news headlines, or financial paragraphs instantly using a deep learning (FinBERT) model.")

# 6. User Input Section
user_text = st.text_area("Enter financial news, tweet, or paragraph:", height=150, placeholder="e.g., $TSLA deliveries beat expectations, stock surges.")

# 7. Classification Logic
if st.button("Classify Sentiment 🚀"):
    if user_text.strip() == "":
        st.warning("⚠️ Please enter some text to analyze.")
    else:
        with st.spinner('Analyzing market sentiment...'):
            # Run prediction
            probs = predict_sentiment(user_text)
            
            # Map labels (FinBERT: 0=positive, 1=negative, 2=neutral)
            labels = ['Bullish 📈', 'Bearish 📉', 'Neutral ⚖️']
            scores = [probs[0], probs[1], probs[2]]
            
            # Determine the dominant sentiment
            best_index = np.argmax(scores)
            sentiment_label = labels[best_index]
            confidence = scores[best_index] * 100

            # 8. Display Results
            st.markdown("---")
            st.subheader("Analysis Results:")
            
            # Highlighted Sentiment Box
            col1, col2 = st.columns([1, 2])
            with col1:
                st.write("**Overall Sentiment:**")
                if best_index == 0:
                    st.markdown(f'<div class="sentiment-box bullish">{sentiment_label}</div>', unsafe_allow_html=True)
                elif best_index == 1:
                    st.markdown(f'<div class="sentiment-box bearish">{sentiment_label}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="sentiment-box neutral">{sentiment_label}</div>', unsafe_allow_html=True)
                
                st.metric(label="Model Confidence", value=f"{confidence:.1f}%")

            # 9. Probability Visualization
            with col2:
                st.write("**Probability Distribution:**")
                # Create a simple horizontal bar chart using Plotly
                fig = px.bar(
                    x=scores,
                    y=labels,
                    orientation='h',
                    labels={'x': 'Probability', 'y': 'Sentiment Class'},
                    color=labels,
                    color_discrete_map={
                        'Bullish 📈': '#10B981', # Green
                        'Bearish 📉': '#EF4444', # Red
                        'Neutral ⚖️': '#9CA3AF'  # Gray
                    },
                    text_auto='.1%'
                )
                
                # Update chart layout for a clean look
                fig.update_layout(
                    showlegend=False,
                    xaxis=dict(range=[0, 1], tickformat='.0%'),
                    margin=dict(l=10, r=10, t=10, b=10),
                    height=250
                )
                fig.update_traces(textposition='outside')
                
                st.plotly_chart(fig, use_container_width=True)

# 10. Sidebar Information
st.sidebar.header("About MarketMood")
st.sidebar.write("This app uses a fine-tuned **FinBERT** (Bidirectional Encoder Representations from Transformers) model, which has been specialized on a large corpus of financial documents.")
st.sidebar.markdown("""
**Classes:**
* **Bullish:** Indicates optimistic or positive market outlook.
* **Bearish:** Indicates pessimistic or negative market outlook.
* **Neutral:** Indicates an objective or mixed sentiment.
""")
st.sidebar.image("https://huggingface.co/front/assets/huggingface_logo-noborder.svg", width=50)
st.sidebar.caption("Powered by Hugging Face Transformers & Streamlit")