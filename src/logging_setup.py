"""JSON logging helpers with conversation-local ids carried by a context variable."""

import json
import logging
from contextvars import ContextVar, Token
from datetime import UTC, datetime

from src.call_records import mask_sensitive_text

conversation_id_var: ContextVar[str | None] = ContextVar("conversation_id", default=None)


class JsonFormatter(logging.Formatter):
    """Format each record as one JSON object with its active conversation id."""

    def format(self, record: logging.LogRecord) -> str:
        """Return the required timestamp, level, message and conversation_id fields."""
        entry = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "message": mask_sensitive_text(record.getMessage()),
            "conversation_id": (
                mask_sensitive_text(conversation_id)
                if (conversation_id := conversation_id_var.get()) is not None
                else None
            ),
        }
        return json.dumps(entry, ensure_ascii=False)


def set_conversation_id(conversation_id: str) -> Token[str | None]:
    """Bind a conversation id to the current synchronous or asynchronous context."""
    return conversation_id_var.set(conversation_id)


def reset_conversation_id(token: Token[str | None]) -> None:
    """Restore the conversation id that was active before the matching bind."""
    conversation_id_var.reset(token)


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure and return the application logger with a JSON stream handler."""
    logger = logging.getLogger("callsathi")
    logger.setLevel(level)
    logger.propagate = False
    if not any(getattr(handler, "_callsathi_json", False) for handler in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        handler._callsathi_json = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
    return logger
