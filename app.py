import pickle
import re
from flask import Flask, render_template, request
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download NLTK resources (only needed once)
nltk.download('stopwords')
nltk.download('wordnet')

app = Flask(__name__)

# Load model and vectorizer
model = pickle.load(open("logistic_model.pkl", "rb"))
tfidf = pickle.load(open("tfidf.pkl", "rb"))

# Initialize stopwords and lemmatizer
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# Preprocessing function
def preprocess(text):
    # Convert to lowercase
    text = str(text).lower()
    
    # Remove special characters and numbers
    text = re.sub(r'[^a-z\s]', '', text)
    
    # Tokenize
    words = text.split()
    
    # Remove stopwords and lemmatize
    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]
    
    # Join back to string
    return ' '.join(words)

# Label mapping
label_map = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}

# Routes
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    review = request.form['review']
    
    # Preprocess the input
    clean = preprocess(review)
    
    # Transform and predict
    vector = tfidf.transform([clean])
    probs = model.predict_proba(vector)[0]
    pred = probs.argmax()
    
    return render_template(
        'index.html',
        review=review,
        sentiment=label_map[pred],
        confidence=f"{round(probs[pred]*100,2)}%"
    )

if __name__ == "__main__":
    app.run(debug=True)
