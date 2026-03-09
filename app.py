# app.py
from flask import Flask, render_template, request, jsonify, session, redirect, url_for
import pickle
from functools import wraps

# Initialize Flask app
app = Flask(__name__)
app.secret_key = 'your-secret-key-change-this-in-production'  # Change this in production!

# Load your trained Logistic Regression model and TF-IDF vectorizer
with open("tfidf.pkl", "rb") as f:
    tfidf = pickle.load(f)

with open("lr_model.pkl", "rb") as f:
    model = pickle.load(f)

# Optional: Map sentiments to emojis
emoji_map = {
    "Positive": "😊",
    "Negative": "😞",
    "Neutral": "😐",
    "Happy": "😃",
    "Sad": "😢",
    "Angry": "😠",
    "Love": "❤️",
    "Fear": "😨",
    "Surprise": "😲"
}

# Simple user database (in production, use a real database)
USERS = {
    'demo': 'password123',
    'admin': 'admin123',
    'user': 'user123'
}

# Decorator to require login
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# Login route
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        data = request.json
        username = data.get("username", "").strip()
        password = data.get("password", "").strip()
        
        if username in USERS and USERS[username] == password:
            session['user_id'] = username
            return jsonify({"success": True, "message": "Login successful"})
        else:
            return jsonify({"success": False, "message": "Invalid credentials"}), 401
    
    return render_template("login.html")

# Logout route
@app.route("/logout")
def logout():
    session.pop('user_id', None)
    return redirect(url_for('login'))

# Home route → render frontend (protected)
@app.route("/")
@login_required
def index():
    return render_template("index.html")

# API route → handle text input (protected)
@app.route("/predict", methods=["POST"])
@login_required
def predict():
    data = request.json
    text = data.get("text", "")

    if not text.strip():
        return jsonify({"error": "Empty text"}), 400

    # Transform text and get prediction
    text_tfidf = tfidf.transform([text])
    pred = model.predict(text_tfidf)[0]

    # Get prediction probability
    prob = model.predict_proba(text_tfidf).max()

    # Get emoji (default 🙂
    emoji = emoji_map.get(pred, "🙂")

    # Send result to frontend
    return jsonify({
        "sentiment": pred,
        "probability": round(float(prob), 4),
        "emotion": emoji
    })

# Run the Flask app
if __name__ == "__main__":
    app.run(debug=True)

    
