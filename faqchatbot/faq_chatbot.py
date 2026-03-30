import pandas as pd
import nltk
import string
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('stopwords')
faq = pd.read_csv("faq.csv")
questions = faq["question"].tolist()
answers = faq["answer"].tolist()
stop_words = set(stopwords.words("english"))

def preprocess(text):
    text = text.lower()
    text = "".join([c for c in text if c not in string.punctuation])
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)
processed_questions = [preprocess(q) for q in questions]
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(processed_questions)
def chatbot_response(user_question):
    user_question = preprocess(user_question)
    user_vec = vectorizer.transform([user_question])
    similarity = cosine_similarity(user_vec, X)
    best_match = similarity.argmax()
    return answers[best_match]
print("FAQ Chatbot Ready! (type 'exit' to stop)")

while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        break
    response = chatbot_response(user_input)
    print("Bot:", response)