import streamlit as st
import json
import nltk
import re
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download required NLTK resources
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('punkt_tab')

st.set_page_config(page_title="FAQ Chatbot", page_icon="🤖", layout="centered")

# Load FAQ data
@st.cache_data
def load_faqs():
    with open('faqs.json', 'r') as file:
        return json.load(file)

faqs = load_faqs()

# NLP Preprocessing function
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    filtered_tokens = [word for word in tokens if word not in stop_words]
    return " ".join(filtered_tokens)

# Prepare dataset queries for vectorization
faq_questions = [faq["question"] for faq in faqs]
processed_questions = [preprocess_text(q) for q in faq_questions]

def get_best_match(user_query, threshold=0.2):
    processed_query = preprocess_text(user_query)
    if not processed_query.strip():
        return "Please ask a specific question so I can assist you."
    
    corpus = processed_questions + [processed_query]
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(corpus)
    
    # Calculate cosine similarity between user query (last item) and all FAQ questions
    cosine_sim = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1]).flatten()
    best_idx = cosine_sim.argmax()
    best_score = cosine_sim[best_idx]
    
    if best_score >= threshold:
        return faqs[best_idx]["answer"]
    else:
        return "I'm sorry, I couldn't find an accurate answer to your question. Please rephrase or contact support."

# Streamlit Chat UI Setup
st.title("🤖 FAQ Assistant")
st.write("Ask me anything about the internship rules, certificates, or task submissions!")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! How can I help you today?"}
    ]

# Render chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User Input Handler
if prompt := st.chat_input("Type your question here..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    response = get_best_match(prompt)
    
    with st.chat_message("assistant"):
        st.markdown(response)
    st.session_state.messages.append({"role": "assistant", "content": response})