"""Flask web server and REST API for Nova Chatbot."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request

from chatbot.engine import ChatbotEngine


def create_app(engine: ChatbotEngine | None = None) -> Flask:
    """Create and configure the Flask chatbot application."""
    base_dir = Path(__file__).resolve().parent
    app = Flask(
        __name__,
        template_folder=str(base_dir / "templates"),
        static_folder=str(base_dir / "static"),
    )
    bot_engine = engine if engine is not None else ChatbotEngine()
    app.config["CHATBOT_ENGINE"] = bot_engine

    @app.get("/")
    def index() -> str:
        return render_template("index.html")

    @app.get("/api/health")
    def health() -> Any:
        return jsonify(bot_engine.status())

    @app.post("/api/chat")
    def chat() -> Any:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "Request body must be valid JSON."}), 400

        message = str(data.get("message", "")).strip()
        if not message:
            return jsonify({"error": "Message cannot be empty."}), 400

        session_id = data.get("session_id")
        response = bot_engine.respond(
            message=message,
            session_id=str(session_id) if session_id is not None else None,
        )
        return jsonify(response.to_dict())

    @app.get("/api/history")
    def history() -> Any:
        session_id = (request.args.get("session_id") or "").strip()
        if not session_id:
            return jsonify({"error": "Query parameter 'session_id' is required."}), 400

        session = bot_engine.sessions.get_or_create(session_id)
        return jsonify(
            {
                "session_id": session.session_id,
                "user_name": session.user_name,
                "created_at": session.created_at,
                "messages": [msg.to_dict() for msg in session.messages],
            }
        )

    @app.post("/api/reset")
    def reset() -> Any:
        data = request.get_json(silent=True) or {}
        session_id = str(data.get("session_id", "")).strip()
        if not session_id:
            return jsonify({"error": "Field 'session_id' is required."}), 400

        new_session = bot_engine.sessions.reset(session_id)
        return jsonify(
            {
                "status": "reset",
                "session_id": new_session.session_id,
                "reply": "Session cleared! Conversation memory has been reset.",
            }
        )

    @app.get("/api/knowledge")
    def list_knowledge() -> Any:
        entries = [entry.to_dict() for entry in bot_engine.knowledge.all_entries()]
        return jsonify(
            {
                "stats": bot_engine.knowledge.stats(),
                "entries": entries,
            }
        )

    @app.post("/api/knowledge")
    def add_knowledge() -> Any:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "Request body must be valid JSON."}), 400

        question = str(data.get("question", "")).strip()
        answer = str(data.get("answer", "")).strip()
        category = str(data.get("category", "custom")).strip() or "custom"
        if not question or not answer:
            return jsonify({"error": "Both 'question' and 'answer' are required."}), 400

        entry = bot_engine.add_knowledge(question=question, answer=answer, category=category)
        return jsonify({"entry": entry.to_dict(), "stats": bot_engine.knowledge.stats()}), 201

    @app.delete("/api/knowledge/<entry_id>")
    def delete_knowledge(entry_id: str) -> Any:
        deleted = bot_engine.delete_knowledge(entry_id)
        if not deleted:
            return jsonify({"error": "Custom entry not found (built-in entries cannot be deleted)."}), 404
        return jsonify({"deleted": entry_id, "stats": bot_engine.knowledge.stats()})

    return app


app = create_app()


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "").lower() in {"1", "true", "yes"}
    app.run(host=host, port=port, debug=debug)
