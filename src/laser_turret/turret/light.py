"""Host driver for the Pico light-source switch (hardware/pico_control).

Protocol: one ASCII command per line (``STATUS``, ``ARM``, ``HB``, ``PULSE n``,
``OFF``), one JSON reply per line. The firmware starts OFF and disarmed, drops
to OFF if no heartbeat arrives within 250 ms, caps each pulse at 100 ms, and
rejects a pulse within 100 ms of the previous one. This driver adds nothing that
could keep the output on: it only sends heartbeats from the caller's loop, so a
stalled loop disarms the Pico. Any unexpected reply turns the output off and
raises ``LightFault``.
"""

from __future__ import annotations

import json
import time
from typing import Any, Protocol

FIRMWARE_VERSION = "pico-cutoff-1"


class LightFault(RuntimeError):
    pass


class LineTransport(Protocol):
    def write(self, data: bytes, timeout_s: float = ...) -> None: ...

    def readline(self, timeout_s: float) -> bytes | None: ...

    def flush_input(self) -> None: ...


class PicoLight:
    def __init__(
        self,
        transport: LineTransport,
        *,
        pulse_ms: int,
        reply_timeout_s: float = 0.10,
        clock=time.monotonic,
    ) -> None:
        if not 1 <= pulse_ms <= 100:
            raise ValueError("pulse_ms must be 1-100 (the firmware cap)")
        self.transport = transport
        self.pulse_ms = pulse_ms
        self.reply_timeout_s = reply_timeout_s
        self.clock = clock
        self.armed = False
        self.heartbeat_ms: int | None = None
        self.last_pulse_s: float | None = None
        self.pulses = 0

    def _exchange(self, command: str) -> dict[str, Any]:
        self.transport.write(command.encode("ascii") + b"\n")
        deadline = self.clock() + self.reply_timeout_s
        while True:
            remaining = deadline - self.clock()
            if remaining <= 0.0:
                raise LightFault(f"no reply to {command!r} from the Pico")
            line = self.transport.readline(remaining)
            if line is None:
                continue
            try:
                reply = json.loads(line)
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue  # boot banner or REPL noise
            if isinstance(reply, dict) and "ok" in reply:
                return reply

    def _require(self, command: str, reply: dict[str, Any], **expected: Any) -> dict[str, Any]:
        mismatched = {
            key: reply.get(key) for key, value in expected.items() if reply.get(key) != value
        }
        if reply.get("ok") is not True or mismatched:
            self.armed = False
            self.off()
            raise LightFault(f"{command} refused by the Pico: {reply}")
        return reply

    def connect(self) -> dict[str, Any]:
        """Check firmware, limits, and that the output is off; leave it OFF."""

        self.transport.flush_input()
        status = self._require("STATUS", self._exchange("STATUS"))
        if status.get("version") != FIRMWARE_VERSION:
            raise LightFault(f"unexpected Pico firmware {status.get('version')!r}")
        if int(status.get("max_pulse_ms", 0)) < self.pulse_ms:
            raise LightFault("configured pulse is longer than the Pico allows")
        self.heartbeat_ms = int(status["heartbeat_ms"])
        if self.heartbeat_ms > 250:
            raise LightFault("Pico heartbeat timeout is longer than expected")
        self._require("OFF", self._exchange("OFF"), armed=False, gp0=0)
        self.armed = False
        return status

    def arm(self) -> None:
        try:
            self._require("ARM", self._exchange("ARM"), armed=True, gp0=0)
            self.armed = True
        except Exception:
            self.off()
            raise

    def heartbeat(self) -> None:
        """Call at least every 100 ms while armed; a missed beat disarms the Pico."""

        if not self.armed:
            return
        try:
            reply = self._exchange("HB")
            if reply.get("ok") is not True or reply.get("armed") is not True:
                raise LightFault(f"Pico disarmed ({reply.get('reason')})")
        except Exception:
            self.off()
            raise

    def pulse(self) -> None:
        if not self.armed:
            raise LightFault("pulse requested while disarmed")
        try:
            self._require(
                f"PULSE {self.pulse_ms}",
                self._exchange(f"PULSE {self.pulse_ms}"),
                armed=True,
                gp0=1,
            )
            self.last_pulse_s = self.clock()
            self.pulses += 1
        except Exception:
            self.off()
            raise

    def off(self) -> None:
        """Best effort OFF/DISARM; never raises."""

        self.armed = False
        try:
            self._exchange("OFF")
        except Exception:  # noqa: BLE001, S110 - the firmware's heartbeat timeout is the backstop
            pass
