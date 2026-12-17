"""Keep a call going when the caller goes quiet: two prompts, then a polite goodbye.

LiveKit's AgentSession owns the clock. With user_away_timeout set (from the scenario's
limits.silence_timeout_seconds), it marks the caller "away" after that many seconds in which
neither side spoke, and only while the bot is listening: never while it speaks, thinks or runs
a tool. LiveKit fires "away" once and then waits; reset_away_timer() moves the caller back to
"listening", which restarts the full timeout. So each "away" here is one silent period:

    1st away -> silence_prompts[0], then restart the timer
    2nd away -> silence_prompts[1], then restart the timer
    next away -> silence_goodbye (cannot be interrupted), then end the call as "silence"

Any caller speech (state "speaking" or a final transcript) resets the count.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any, Protocol

from config.scenario import ScenarioConfig
from src.conversation_manager import ConversationContext

SILENCE_ENDED_REASON = "silence"


class _Speech(Protocol):
    """The part of a LiveKit SpeechHandle used here."""

    async def wait_for_playout(self) -> None:
        """Wait until the line has finished playing."""


class _Session(Protocol):
    """The part of a LiveKit AgentSession used here."""

    agent_state: str
    user_state: str

    def say(self, text: str, *, allow_interruptions: bool = ...) -> Any:
        """Speak a fixed line."""

    def reset_away_timer(self) -> None:
        """Move an away caller back to listening and restart the away timeout."""


class SilenceHandler:
    """React to one call's away events. All counters live in the call's ConversationContext."""

    def __init__(
        self,
        context: ConversationContext,
        scenario: ScenarioConfig,
        session: _Session,
        end_call: Callable[[str], None],
        logger: logging.Logger | None = None,
    ) -> None:
        """Bind the handler to one call, its session, and the callback that ends the call."""
        self.context = context
        self.scenario = scenario
        self.session = session
        self.end_call = end_call
        self.logger = logger or logging.getLogger("callsathi.silence")

    def on_user_state_changed(self, event: object) -> None:
        """Count a silent period on "away"; reset the count when the caller starts speaking."""
        new_state = getattr(event, "new_state", None)
        if new_state == "speaking":
            self.caller_spoke()
        elif new_state == "away":
            runtime = self.context.runtime_state()
            if runtime.silence_task is None or runtime.silence_task.done():
                runtime.silence_task = asyncio.create_task(
                    self._handle_away(), name=f"callsathi-silence-{self.context.conversation_id}"
                )

    def on_user_input_transcribed(self, event: object) -> None:
        """Reset the count on any final transcript with words in it."""
        if getattr(event, "is_final", False) and str(getattr(event, "transcript", "")).strip():
            self.caller_spoke()

    def caller_spoke(self) -> None:
        """Start the silence sequence again from the first prompt."""
        self.context.runtime_state().silence_prompts_given = 0

    async def aclose(self) -> None:
        """Cancel a prompt still in progress when the call ends."""
        task = self.context.runtime_state().silence_task
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _handle_away(self) -> None:
        """Say the next silence line, or the goodbye and end the call. Never raises."""
        runtime = self.context.runtime_state()
        try:
            if runtime.silence_goodbye_started or runtime.end_call_after_reply:
                return
            if self.session.agent_state != "listening" or self.session.user_state != "away":
                # The bot started speaking or thinking, or the caller came back: no prompt now.
                self.session.reset_away_timer()
                return
            lines = self.scenario.caller_handling
            language = self.context.current_language
            if runtime.silence_prompts_given < len(lines.silence_prompts):
                line = lines.silence_prompts[runtime.silence_prompts_given].model_dump()[language]
                runtime.silence_prompts_given += 1
                self.logger.info(
                    "silence_prompt number=%s language=%s", runtime.silence_prompts_given, language
                )
                await self.session.say(line).wait_for_playout()
                self.session.reset_away_timer()
                return
            runtime.silence_goodbye_started = True
            self.logger.info("silence_goodbye language=%s", language)
            line = lines.silence_goodbye.model_dump()[language]
            await self.session.say(line, allow_interruptions=False).wait_for_playout()
            self.end_call(SILENCE_ENDED_REASON)
        except asyncio.CancelledError:
            raise
        except Exception:
            self.logger.exception("silence_handler_failed")
