from flask import Flask, request, jsonify, send_from_directory
from rag_pipeline import ask_question
import os

app = Flask(__name__)

@app.route("/", methods=["GET"])
def home():
    return send_from_directory(".", "index.html")

@app.route("/ask", methods=["POST"])
def ask():
    try:
        # attempt to parse JSON safely
        data = request.get_json(force=True, silent=True)
        if data is None:
            return jsonify({"error": "Invalid JSON in request"}), 400

        query = data.get("query", "")
        if not query:
            return jsonify({"error": "No query provided"}), 400

        result = ask_question(query)
        return jsonify(result)
    except Exception as e:
        # log the traceback to the server console and return JSON error
        import traceback
        traceback_str = traceback.format_exc()
        print(traceback_str)
        return jsonify({"error": "Server error", "details": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)