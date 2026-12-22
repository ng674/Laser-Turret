"""Install Pico cutoff; run only with E3 unplugged and E17 disconnected."""
import argparse
import ast
import base64
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
from pico_usb import Console


def install(port):
    root = Path(__file__).parent
    report = dict(time_utc=datetime.now(timezone.utc).isoformat(), port=port)
    console = Console(port)
    try:
        console.raw()
        identity = console.execute("import os; print(os.uname().machine)")
        if identity != "Raspberry Pi Pico with RP2040":
            raise RuntimeError("Unexpected board: " + identity)
        report["board"] = identity
        console.execute("from machine import Pin; Pin(0, Pin.OUT, value=0)")
        backup_dir = root / "backups" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup_dir.mkdir(parents=True, exist_ok=True)
        names = ast.literal_eval(console.execute("print(os.listdir())"))
        report["backed_up"] = []
        for name in ("main.py", "switch_controller.py"):
            if name in names:
                code = "with open(%r, 'rb') as f: data=f.read()\nprint(repr(data))" % name
                original = ast.literal_eval(console.execute(code))
                (backup_dir / name).write_bytes(original)
                report["backed_up"].append(name)
        report["firmware_sha256"] = {}
        # Replace the entrypoint last; verify exact bytes before resetting.
        for name in ("switch_controller.py", "main.py"):
            content = (root / name).read_bytes()
            console.execute("f=open(%r, 'wb'); f.close()" % (name + ".new"))
            for index in range(0, len(content), 256):
                chunk = base64.b64encode(content[index:index + 256]).decode()
                console.execute("import binascii\nwith open(%r, 'ab') as f: f.write(binascii.a2b_base64(%r))" % (name + ".new", chunk))
            digest = console.execute("import hashlib, binascii\nwith open(%r, 'rb') as f: data=f.read()\nprint(binascii.hexlify(hashlib.sha256(data).digest()).decode())" % (name + ".new"))
            expected = hashlib.sha256(content).hexdigest()
            if digest != expected:
                raise RuntimeError("Firmware verification failed for " + name)
            console.execute("os.rename(%r, %r)" % (name + ".new", name))
            report["firmware_sha256"][name] = digest
        console.write(b"\x02")
        console.drain(.1)
        console.write(b"\x04")
        startup = console.until(b"\n", 5)
        # Soft reset produces a banner before the JSON readiness response.
        while b'"ready"' not in startup:
            startup = console.until(b"\n", 5)
        ready = json.loads(startup)
        assert ready["gp0"] == 0 and not ready["armed"]
        report["startup"] = ready
        def command(text):
            console.write((text + "\n").encode())
            return json.loads(console.until(b"\n", 2))
        results = []
        import time
        results.append(command("PULSE 100"))
        assert not results[-1]["ok"] and results[-1]["gp0"] == 0
        results.append(command("ARM"))
        results.append(command("PULSE 100"))
        assert results[-1]["gp0"] == 1
        time.sleep(.13)
        results.append(command("STATUS"))
        assert results[-1]["gp0"] == 0 and results[-1]["reason"] == "pulse_complete"
        command("OFF")
        command("ARM")
        time.sleep(.19)
        pulse = command("PULSE 100")
        assert pulse["gp0"] == 1, pulse
        # Only ~60 ms of lease remains: heartbeat must cut this pulse early.
        time.sleep(.08)
        expired = command("STATUS")
        assert expired["gp0"] == 0 and not expired["armed"] and expired["reason"] == "heartbeat_timeout", expired
        report["pulse_and_timeout_checks"] = results + [pulse, expired]
        report["final_status"] = command("OFF")
        assert report["final_status"]["gp0"] == 0
        report["passed"] = True
        (root / "installation_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    finally:
        # Even an interrupted host test requests OFF if the app is still running.
        try:
            console.write(b"OFF\n")
        finally:
            console.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True)
    install(parser.parse_args().port)
