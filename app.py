"""
DOBI - Flask backend (API only)
--------------------------------
Serves /api/chat and /api/reset. Deployed on Render as a standalone
API — the frontend (index.html) is deployed separately on Vercel and
calls this backend's public URL directly.

Local setup:
1. pip install -r requirements.txt
2. Set your key:  export GROQ_API_KEY="your-key-here"
3. Run:  python app.py
4. Test: http://127.0.0.1:5000/api/chat
"""

import os
from flask import Flask, request, jsonify
from flask_cors import CORS
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()  # loads variables from a local .env file (not committed to git)

app = Flask(__name__)

# Allow requests from your Vercel frontend. Replace with your actual
# Vercel domain once you have it, or leave "*" while testing.
CORS(app, resources={r"/api/*": {"origins": "*"}})

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
MODEL_NAME = "openai/gpt-oss-120b"  # Groq's current general-purpose model

SYSTEM_PROMPT = (
    "You are DOBI, a friendly, helpful, and slightly witty AI assistant. "
    "You keep answers clear and concise, and you're always encouraging. "
    "If you don't know something, admit it honestly."
)

# We don't raise at import time if the key is missing, so the server can
# still boot and return a clear JSON error instead of crashing entirely.
client = OpenAI(api_key=GROQ_API_KEY or "missing-key", base_url=GROQ_BASE_URL)

# Simple in-memory conversation history (single user, resets on server restart)
conversation_history = [{"role": "system", "content": SYSTEM_PROMPT}]


@app.route("/")
def home():
    return jsonify({"status": "DOBI backend is running"})


@app.route("/api/chat", methods=["POST"])
def chat():
    if not GROQ_API_KEY:
        return jsonify({
            "error": "GROQ_API_KEY is not set on the server. "
                     "Add it in Render: Environment tab, then it will "
                     "auto-redeploy."
        }), 500

    data = request.get_json(force=True)
    user_message = (data.get("message") or "").strip()

    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    conversation_history.append({"role": "user", "content": user_message})

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=conversation_history,
            max_tokens=500,
        )
        reply = response.choices[0].message.content
        conversation_history.append({"role": "assistant", "content": reply})
        return jsonify({"reply": reply})

    except Exception as e:
        # Return the real error so it's visible in the browser Network tab.
        return jsonify({"error": f"Groq API error ({type(e).__name__}): {str(e)}"}), 500


@app.route("/api/reset", methods=["POST"])
def reset():
    global conversation_history
    conversation_history = [{"role": "system", "content": SYSTEM_PROMPT}]
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
