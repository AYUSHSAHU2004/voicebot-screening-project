"""Hand the call to a new agent before Sarvam's 30-minute transcription limit (Phase 28).

Sarvam ends a transcription session at 30 minutes and the plugin does not reconnect. Swapping
the agent with session.update_agent() makes LiveKit build a new transcription pipeline, which
opens a new Sarvam stream: in 1.9.3 AgentActivity._detach_reusable_resources only carries the
old pipeline over when both agents use the default stt_node, and PresaleAgent overrides it.

Timeline for each stream: after the rotate time, wait for a quiet moment (caller not speaking,
bot listening, nothing queued to say, no tool running) that lasts longer than the endpointing
delay, so a caller turn that is still being committed is not cut off. If none comes within the
quiet wait, hand over when the next bot reply ends. Then start the timer again.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from src.conversation_manager import ConversationContext

_QUIET_USER_STATES = frozenset({"listening", "away"})


class SttRotation:
    """One call's handover timer. Its counter and task live in the call's ConversationContext."""

    def __init__(
        self,
        context: ConversationContext,
        session: Any,
        rotate_after_seconds: float,
        quiet_wait_seconds: float,
        quiet_hold_seconds: float,
        logger: logging.Logger,
        poll_seconds: float = 0.25,
    ) -> None:
        """Bind the call's session and timings; nothing starts until start()."""
        if rotate_after_seconds <= 0 or quiet_wait_seconds <= 0 or quiet_hold_seconds < 0:
            raise ValueError("rotation times must be positive")
        self.context = context
        self.session = session
        self.rotate_after_seconds = rotate_after_seconds
        self.quiet_wait_seconds = quiet_wait_seconds
        self.quiet_hold_seconds = quiet_hold_seconds
        self.logger = logger
        self.poll_seconds = poll_seconds
        self._waiting_for_reply_end = False
        self._reply_ended = asyncio.Event()

    def start(self) -> None:
        """Start the timer for the stream that is open now."""
        runtime = self.context.runtime_state()
        if runtime.stt_rotation_task is None or runtime.stt_rotation_task.done():
            runtime.stt_rotation_task = asyncio.create_task(
                self._run(), name=f"callsathi-stt-rotation-{self.context.conversation_id}"
            )

    def on_agent_state_changed(self, event: object) -> None:
        """Note the end of a bot reply (speaking to listening) while waiting for one."""
        if (
            self._waiting_for_reply_end
            and getattr(event, "old_state", None) == "speaking"
            and getattr(event, "new_state", None) == "listening"
        ):
            self._reply_ended.set()

    def is_quiet(self) -> bool:
        """Whether nobody is speaking, nothing is queued to say and no reply or tool is running."""
        return (
            getattr(self.session, "user_state", None) in _QUIET_USER_STATES
            and getattr(self.session, "agent_state", None) == "listening"
            and getattr(self.session, "current_speech", None) is None
        )

    async def _run(self) -> None:
        """Hand over once per rotate period, for as long as the call lasts."""
        while True:
            await asyncio.sleep(self.rotate_after_seconds)
            self.logger.info(
                "stt_rotation_due handovers_so_far=%d; waiting for a quiet moment",
                self.context.runtime_state().stt_handovers,
            )
            while True:
                mode = await self._wait_for_moment()
                if self._hand_over(mode):
                    break

    async def _wait_for_moment(self) -> str:
        """Return "quiet" at a long enough pause, or "after_reply" when a late reply ends."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.quiet_wait_seconds
        quiet_since: float | None = None
        self._waiting_for_reply_end = False
        self._reply_ended.clear()
        try:
            while True:
                now = loop.time()
                if self.is_quiet():
                    quiet_since = now if quiet_since is None else quiet_since
                    if now - quiet_since >= self.quiet_hold_seconds:
                        return "quiet"
                else:
                    quiet_since = None
                if now >= deadline and not self._waiting_for_reply_end:
                    self._waiting_for_reply_end = True
                    self.logger.info(
                        "stt_rotation_no_quiet_moment after_seconds=%s; "
                        "handing over when the next bot reply ends",
                        self.quiet_wait_seconds,
                    )
                if self._reply_ended.is_set():
                    return "after_reply"
                try:
                    await asyncio.wait_for(self._reply_ended.wait(), self.poll_seconds)
                except TimeoutError:
                    pass
        finally:
            self._waiting_for_reply_end = False

    def _hand_over(self, mode: str) -> bool:
        """Swap in the current agent's successor; return False (and log) if LiveKit refuses."""
        runtime = self.context.runtime_state()
        try:
            current = self.session.current_agent
            successor = current.successor()
            self.session.update_agent(successor)
        except Exception:
            self.logger.exception("stt_rotation_handover_failed mode=%s; trying again", mode)
            return False
        runtime.stt_handovers += 1
        self.logger.info(
            "stt_rotation_handover handover=%d mode=%s next_stream=%d",
            runtime.stt_handovers,
            mode,
            getattr(successor, "stt_stream_number", runtime.stt_handovers + 1),
        )
        return True

    async def aclose(self) -> None:
        """Stop the timer when the call ends."""
        task = self.context.runtime_state().stt_rotation_task
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
