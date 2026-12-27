"""Core chatbot engine coordinating slash commands, skills, NLP retrieval, and sessions."""

from __future__ import annotations

import secrets
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from chatbot.knowledge import KnowledgeEntry, KnowledgeStore
from chatbot.llm import GeminiClient
from chatbot.nlp import TfidfMatcher
from chatbot.skills import run_skills


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class ChatMessage:
    """Single message turn stored in a conversation session."""

    role: str
    text: str
    timestamp: str
    source: str = "user"
    confidence: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "text": self.text,
            "timestamp": self.timestamp,
            "source": self.source,
            "confidence": self.confidence,
        }


@dataclass
class SessionState:
    """Conversation state for a single user session."""

    session_id: str
    user_name: str | None = None
    messages: list[ChatMessage] = field(default_factory=list)
    created_at: str = field(default_factory=_utc_iso)

    def add_message(
        self,
        role: str,
        text: str,
        source: str = "user",
        confidence: float | None = None,
    ) -> ChatMessage:
        msg = ChatMessage(
            role=role,
            text=text,
            timestamp=_utc_iso(),
            source=source,
            confidence=confidence,
        )
        self.messages.append(msg)
        return msg


@dataclass
class EngineResponse:
    """Structured response produced by ChatbotEngine.respond()."""

    reply: str
    session_id: str
    source: str
    confidence: float
    suggestions: list[str] = field(default_factory=list)
    timestamp: str = field(default_factory=_utc_iso)
    mode: str = "local-nlp"
    user_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "reply": self.reply,
            "session_id": self.session_id,
            "source": self.source,
            "confidence": self.confidence,
            "suggestions": self.suggestions,
            "timestamp": self.timestamp,
            "mode": self.mode,
            "user_name": self.user_name,
        }


class SessionStore:
    """Thread-safe in-memory conversation session manager."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._sessions: dict[str, SessionState] = {}

    def get_or_create(self, session_id: str | None = None) -> SessionState:
        with self._lock:
            sid = (session_id or "").strip() or uuid.uuid4().hex[:12]
            if sid not in self._sessions:
                self._sessions[sid] = SessionState(session_id=sid)
            return self._sessions[sid]

    def reset(self, session_id: str) -> SessionState:
        with self._lock:
            self._sessions[session_id] = SessionState(session_id=session_id)
            return self._sessions[session_id]

    def active_count(self) -> int:
        with self._lock:
            return len(self._sessions)


class ChatbotEngine:
    """Coordinates slash commands, built-in skills, TF-IDF KB matching, and optional LLM."""

    DEFAULT_SUGGESTIONS = [
        "What can you do?",
        "Calculate (18 * 5) + sqrt(81)",
        "Roll 2d6",
        "Tell me a joke",
    ]

    def __init__(
        self,
        knowledge_path: Path | None = None,
        custom_knowledge_path: Path | None = None,
        llm_client: GeminiClient | None = None,
        match_threshold: float = 0.36,
    ) -> None:
        default_kb = Path(__file__).resolve().parent.parent / "data" / "knowledge_base.json"
        self.knowledge = KnowledgeStore(
            base_path=knowledge_path or default_kb,
            custom_path=custom_knowledge_path,
        )
        self.sessions = SessionStore()
        self.llm = llm_client if llm_client is not None else GeminiClient()
        self.match_threshold = match_threshold
        self._lock = threading.RLock()
        self._matcher = self._build_matcher()

    @property
    def mode_label(self) -> str:
        return "hybrid-llm" if self.llm.enabled else "local-nlp"

    def _build_matcher(self) -> TfidfMatcher:
        pairs: list[tuple[str, str]] = []
        for entry in self.knowledge.all_entries():
            for pattern in entry.patterns:
                pairs.append((entry.id, pattern))
        return TfidfMatcher(pairs)

    def refresh_index(self) -> None:
        """Rebuild the TF-IDF search index after knowledge base updates."""
        with self._lock:
            self._matcher = self._build_matcher()

    def add_knowledge(self, question: str, answer: str, category: str = "custom") -> KnowledgeEntry:
        entry = self.knowledge.add_custom_entry(question, answer, category=category)
        self.refresh_index()
        return entry

    def delete_knowledge(self, entry_id: str) -> bool:
        deleted = self.knowledge.delete_custom_entry(entry_id)
        if deleted:
            self.refresh_index()
        return deleted

    def status(self) -> dict[str, Any]:
        kb_stats = self.knowledge.stats()
        return {
            "status": "ok",
            "bot_name": "Nova",
            "mode": self.mode_label,
            "llm_enabled": self.llm.enabled,
            "active_sessions": self.sessions.active_count(),
            **kb_stats,
        }

    def respond(self, message: str, session_id: str | None = None) -> EngineResponse:
        """Process a user message within a session and return an EngineResponse."""
        session = self.sessions.get_or_create(session_id)
        cleaned = (message or "").strip()

        if not cleaned:
            return EngineResponse(
                reply="Please type a message or command (try `/help`).",
                session_id=session.session_id,
                source="validation",
                confidence=1.0,
                suggestions=self.DEFAULT_SUGGESTIONS,
                mode=self.mode_label,
                user_name=session.user_name,
            )

        if cleaned.startswith("/"):
            return self._handle_command(cleaned, session)

        history_snapshot = [m.to_dict() for m in session.messages]
        session.add_message("user", cleaned, source="user")

        skill_result = run_skills(cleaned, session)
        if skill_result is not None:
            return self._finalize(
                session=session,
                reply=skill_result.reply,
                source=f"skill:{skill_result.skill_name}",
                confidence=skill_result.confidence,
                suggestions=skill_result.suggestions or self.DEFAULT_SUGGESTIONS,
            )

        with self._lock:
            kb_match = self._matcher.match(cleaned, threshold=self.match_threshold)

        if kb_match is not None:
            entry = self.knowledge.get_entry(kb_match.entry_id)
            if entry is not None and entry.responses:
                reply = secrets.choice(entry.responses)
                if entry.id == "greeting" and session.user_name:
                    reply = f"Hello again, **{session.user_name}**! {reply}"
                source = f"kb:{entry.id}" if not entry.custom else f"custom:{entry.id}"
                return self._finalize(
                    session=session,
                    reply=reply,
                    source=source,
                    confidence=kb_match.score,
                    suggestions=entry.suggestions or self.DEFAULT_SUGGESTIONS,
                )

        if self.llm.enabled:
            llm_reply = self.llm.generate_reply(cleaned, history_snapshot)
            if llm_reply:
                return self._finalize(
                    session=session,
                    reply=llm_reply,
                    source="llm:gemini",
                    confidence=0.85,
                    suggestions=["What can you do?", "/reset"],
                )

        fallback_reply = (
            "I'm not sure I have an answer for that yet. You can ask about Python/Flask, "
            "run math like `sqrt(144) + 8`, or teach me right now with:\n"
            f"`/teach {cleaned} => <your answer>`"
        )
        return self._finalize(
            session=session,
            reply=fallback_reply,
            source="fallback",
            confidence=0.0,
            suggestions=[
                "What can you do?",
                f"/teach {cleaned} => Here is the answer",
                "/help",
            ],
        )

    def _finalize(
        self,
        session: SessionState,
        reply: str,
        source: str,
        confidence: float,
        suggestions: list[str],
    ) -> EngineResponse:
        msg = session.add_message("bot", reply, source=source, confidence=confidence)
        return EngineResponse(
            reply=reply,
            session_id=session.session_id,
            source=source,
            confidence=confidence,
            suggestions=suggestions,
            timestamp=msg.timestamp,
            mode=self.mode_label,
            user_name=session.user_name,
        )

    def _handle_command(self, command_text: str, session: SessionState) -> EngineResponse:
        parts = command_text.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd == "/help":
            reply = (
                "**Available Commands**:\n"
                "- `/help` — show this command reference\n"
                "- `/teach <question> => <answer>` — add a new Q&A entry to my knowledge base\n"
                "- `/stats` — show engine mode, session turns, and knowledge counts\n"
                "- `/history` — summarize messages in the current session\n"
                "- `/reset` — clear conversation history and remembered name"
            )
            return EngineResponse(
                reply=reply,
                session_id=session.session_id,
                source="command:help",
                confidence=1.0,
                suggestions=["/stats", "What can you do?", "Roll 2d6"],
                mode=self.mode_label,
                user_name=session.user_name,
            )

        if cmd in ("/reset", "/clear"):
            new_session = self.sessions.reset(session.session_id)
            return EngineResponse(
                reply="Session cleared! Conversation memory has been reset.",
                session_id=new_session.session_id,
                source="command:reset",
                confidence=1.0,
                suggestions=self.DEFAULT_SUGGESTIONS,
                mode=self.mode_label,
                user_name=None,
            )

        if cmd == "/teach":
            if "=>" not in arg:
                return EngineResponse(
                    reply="Usage: `/teach <question> => <answer>`\nExample: `/teach What is FastAPI? => A modern Python web API framework.`",
                    session_id=session.session_id,
                    source="command:teach",
                    confidence=1.0,
                    mode=self.mode_label,
                    user_name=session.user_name,
                )
            question, answer = arg.split("=>", maxsplit=1)
            try:
                entry = self.add_knowledge(question, answer)
            except ValueError as exc:
                return EngineResponse(
                    reply=f"Could not save entry: {exc}",
                    session_id=session.session_id,
                    source="command:teach",
                    confidence=1.0,
                    mode=self.mode_label,
                    user_name=session.user_name,
                )
            return EngineResponse(
                reply=f"Learned new Q&A (`{entry.id}`):\n- **Q:** {entry.patterns[0]}\n- **A:** {entry.responses[0]}",
                session_id=session.session_id,
                source="command:teach",
                confidence=1.0,
                suggestions=[entry.patterns[0], "/stats"],
                mode=self.mode_label,
                user_name=session.user_name,
            )

        if cmd == "/stats":
            info = self.status()
            reply = (
                f"**Engine Status**:\n"
                f"- **Mode**: `{info['mode']}`\n"
                f"- **Built-in entries**: {info['builtin_entries']}\n"
                f"- **Custom learned entries**: {info['custom_entries']}\n"
                f"- **Messages in this session**: {len(session.messages)}\n"
                f"- **Remembered user name**: {session.user_name or 'None'}"
            )
            return EngineResponse(
                reply=reply,
                session_id=session.session_id,
                source="command:stats",
                confidence=1.0,
                suggestions=["/help", "What can you do?"],
                mode=self.mode_label,
                user_name=session.user_name,
            )

        if cmd == "/history":
            if not session.messages:
                reply = "No messages recorded in this session yet."
            else:
                lines = [
                    f"- **{m.role.title()}**: {m.text[:80]}{'...' if len(m.text) > 80 else ''}"
                    for m in session.messages[-10:]
                ]
                reply = f"Recent session messages ({len(session.messages)} total):\n" + "\n".join(lines)
            return EngineResponse(
                reply=reply,
                session_id=session.session_id,
                source="command:history",
                confidence=1.0,
                mode=self.mode_label,
                user_name=session.user_name,
            )

        return EngineResponse(
            reply=f"Unknown command `{cmd}`. Type `/help` to see supported commands.",
            session_id=session.session_id,
            source="command:unknown",
            confidence=1.0,
            suggestions=["/help", "/stats", "/reset"],
            mode=self.mode_label,
            user_name=session.user_name,
        )
