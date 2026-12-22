"""Minimal POSIX serial port for the servo bus adapter and the Pico (macOS, Linux).

Uses the same raw-tty setup as the bench tools in hardware/bench. On macOS a
non-standard rate such as 1,000,000 baud is set with the ``IOSSIOSPEED`` ioctl,
exactly as ``servo_tracking_demo.py`` does. Ports are never guessed: pass the
explicit ``/dev/cu.usbmodem...`` path for each device.
"""

from __future__ import annotations

import glob
import os
import select
import struct
import subprocess
import sys
import time

MACOS_IOSSIOSPEED = 0x80045402


def list_candidate_ports() -> list[str]:
    """USB serial device paths, for the operator to choose from (nothing is opened)."""

    patterns = ["/dev/cu.usb*"] if sys.platform == "darwin" else ["/dev/ttyACM*", "/dev/ttyUSB*"]
    return sorted(path for pattern in patterns for path in glob.glob(pattern))


class SerialPort:
    def __init__(self, path: str, baudrate: int) -> None:
        if os.name != "posix":
            raise RuntimeError("live hardware access needs macOS or Linux (POSIX serial ports)")
        import fcntl
        import termios
        import tty

        self.path = path
        self._termios = termios
        owner = subprocess.run(["lsof", "-t", path], capture_output=True, text=True, check=False)
        if owner.stdout.strip() or owner.returncode not in (0, 1):
            raise RuntimeError(f"{path}: already owned or exclusive-ownership check failed")
        self.fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        self._saved = termios.tcgetattr(self.fd)
        self._buffer = b""
        try:
            fcntl.ioctl(self.fd, termios.TIOCEXCL)
            tty.setraw(self.fd)
            attributes = termios.tcgetattr(self.fd)
            attributes[2] |= termios.CLOCAL | termios.CREAD
            standard = getattr(termios, f"B{baudrate}", None)
            if standard is not None:
                attributes[4] = attributes[5] = standard
                termios.tcsetattr(self.fd, termios.TCSANOW, attributes)
            elif sys.platform == "darwin":
                attributes[4] = attributes[5] = termios.B9600
                termios.tcsetattr(self.fd, termios.TCSANOW, attributes)
                fcntl.ioctl(self.fd, MACOS_IOSSIOSPEED, struct.pack("I", baudrate))
            else:
                raise ValueError(f"baud rate {baudrate} is not supported on this platform")
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        try:
            import fcntl

            fcntl.ioctl(self.fd, self._termios.TIOCNXCL)
            self._termios.tcsetattr(self.fd, self._termios.TCSANOW, self._saved)
        finally:
            os.close(self.fd)

    def write(self, data: bytes, timeout_s: float = 0.5) -> None:
        deadline = time.monotonic() + timeout_s
        while data:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise TimeoutError(f"{self.path}: write timed out")
            if select.select([], [self.fd], [], remaining)[1]:
                try:
                    data = data[os.write(self.fd, data) :]
                except BlockingIOError:
                    pass

    def read(self, timeout_s: float) -> bytes:
        """Whatever arrives within ``timeout_s`` (at least one chunk if any arrives)."""

        if self._buffer:
            data, self._buffer = self._buffer, b""
            return data
        if not select.select([self.fd], [], [], max(timeout_s, 0.0))[0]:
            return b""
        try:
            data = os.read(self.fd, 4096)
        except BlockingIOError:
            return b""
        if not data:
            raise ConnectionError(f"{self.path}: device disconnected")
        return data

    def readline(self, timeout_s: float) -> bytes | None:
        deadline = time.monotonic() + timeout_s
        while b"\n" not in self._buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return None
            if not select.select([self.fd], [], [], remaining)[0]:
                return None
            try:
                chunk = os.read(self.fd, 4096)
            except BlockingIOError:
                continue
            if not chunk:
                raise ConnectionError(f"{self.path}: device disconnected")
            self._buffer += chunk
        line, _, self._buffer = self._buffer.partition(b"\n")
        return line.rstrip(b"\r")

    def flush_input(self) -> None:
        self._buffer = b""
        self._termios.tcflush(self.fd, self._termios.TCIFLUSH)
