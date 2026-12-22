"""Small macOS USB console helper. No servo commands or automatic port guessing."""
import os
import select
import time
import tty


class Console:
    def __init__(self, port):
        self.fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        tty.setraw(self.fd)
        self.buffer = b""

    def close(self):
        os.close(self.fd)

    def write(self, data):
        end = time.monotonic() + 3
        while data:
            if time.monotonic() >= end:
                raise TimeoutError("USB write timed out")
            if select.select([], [self.fd], [], .05)[1]:
                try:
                    sent = os.write(self.fd, data)
                    data = data[sent:]
                except BlockingIOError:
                    pass

    def until(self, marker, timeout=3):
        end = time.monotonic() + timeout
        while marker not in self.buffer:
            if time.monotonic() >= end:
                raise TimeoutError("USB response timed out: " + repr(self.buffer[-300:]))
            if select.select([self.fd], [], [], .05)[0]:
                try:
                    block = os.read(self.fd, 4096)
                    if not block:
                        raise ConnectionError("Pico USB disconnected")
                    self.buffer += block
                except BlockingIOError:
                    pass
        index = self.buffer.index(marker) + len(marker)
        result, self.buffer = self.buffer[:index], self.buffer[index:]
        return result

    def drain(self, duration=.15):
        end = time.monotonic() + duration
        out, self.buffer = self.buffer, b""
        while time.monotonic() < end:
            if select.select([self.fd], [], [], .01)[0]:
                try:
                    out += os.read(self.fd, 4096)
                except BlockingIOError:
                    pass
        return out

    def raw(self):
        self.write(b"\x03\x03")
        self.drain(.2)
        self.write(b"\x01")
        return self.until(b"raw REPL; CTRL-B to exit\r\n>")

    def execute(self, code, timeout=4):
        # Keep individual transfers short enough for the raw REPL input buffer.
        data = code.encode()
        for start in range(0, len(data), 128):
            self.write(data[start:start + 128])
            time.sleep(.005)
        self.write(b"\x04")
        reply = self.until(b"\x04\x04>", timeout)
        if not reply.startswith(b"OK"):
            raise RuntimeError("Raw REPL execution failed: " + repr(reply))
        body = reply[2:-3]
        if b"\x04" in body or b"Traceback" in body:
            raise RuntimeError("Pico exception: " + body.decode(errors="replace"))
        return body.decode().strip()
