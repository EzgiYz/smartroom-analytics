from pathlib import Path
import argparse
import ipaddress
import json
import os
import shutil
import signal
import socket
import subprocess
import time
import urllib.request


ROOT = Path(__file__).resolve().parents[1]

RUNTIME = ROOT / "runtime/service-manager"
LOGS = RUNTIME / "logs"
PIDS = RUNTIME / "pids"

LOGS.mkdir(parents=True, exist_ok=True)
PIDS.mkdir(parents=True, exist_ok=True)


def get_wsl_ip():

    addresses = subprocess.check_output(
        ["hostname", "-I"],
        text=True
    ).split()

    for address in addresses:

        ip = ipaddress.ip_address(address)

        if ip.version == 4 and not ip.is_loopback:
            return address

    raise RuntimeError("WSL IPv4 address not found")


def services():

    ip = get_wsl_ip()

    return {

        "kafka": {
            "command": [
                str(ROOT / "scripts/start_kafka.sh")
            ],
            "host": "127.0.0.1",
            "port": 19092,
            "timeout": 90
        },

        "spark": {
            "command": [
                str(ROOT / "scripts/start_streaming.sh"),
                "--trigger", "5",
                "--max-offsets", "500"
            ],
            "host": "127.0.0.1",
            "port": 4040,
            "timeout": 180
        },

        "spark-ui": {
            "command": [
                "socat",
                f"TCP-LISTEN:14040,bind={ip},reuseaddr,fork",
                "TCP:127.0.0.1:4040"
            ],
            "host": ip,
            "port": 14040,
            "timeout": 15
        },

        "dashboard": {
            "command": [
                str(ROOT / "scripts/start_dashboard.sh")
            ],
            "host": "127.0.0.1",
            "port": 8501,
            "timeout": 60
        }
    }


def pid_file(name):
    return PIDS / f"{name}.json"


def log_file(name):
    return LOGS / f"{name}.log"


def process_identity(pid):

    try:

        stat = Path(
            f"/proc/{pid}/stat"
        ).read_text()

        fields = stat.rsplit(")", 1)[1].split()

        if fields[0] == "Z":
            return None

        return fields[19]

    except (OSError, IndexError):
        return None


def managed_pid(name):

    path = pid_file(name)

    if not path.exists():
        return None

    try:

        state = json.loads(path.read_text())

        pid = int(state["pid"])

        if process_identity(pid) == state["start_time"]:
            return pid

    except (OSError, ValueError, KeyError):
        pass

    return None


def port_open(host, port):

    try:

        with socket.create_connection(
            (host, port),
            timeout=1
        ):
            return True

    except OSError:
        return False


def kafka_ready():

    kafka_home = Path(
        os.environ.get(
            "KAFKA_HOME",
            str(Path.home() / "big-data-project3/kafka")
        )
    )

    command = [
        str(kafka_home / "bin/kafka-topics.sh"),
        "--bootstrap-server",
        "127.0.0.1:19092",
        "--list"
    ]

    try:

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=10
        )

        return (
            result.returncode == 0
            and "smartroom-sensor-events"
            in result.stdout.splitlines()
        )

    except (OSError, subprocess.TimeoutExpired):
        return False


def service_ready(name, config):

    if not port_open(
        config["host"],
        config["port"]
    ):
        return False

    if name == "kafka":
        return kafka_ready()

    if name == "spark":

        if not log_file(name).exists():
            return False

        content = log_file(name).read_text(
            errors="replace"
        )

        return "[OK] Streaming query started" in content

    if name == "dashboard":

        try:

            with urllib.request.urlopen(
                "http://127.0.0.1:8501/_stcore/health",
                timeout=2
            ) as response:

                return response.status == 200

        except OSError:
            return False

    return True


def start_service(name, config):

    existing = managed_pid(name)

    if existing:

        if service_ready(name, config):

            print(
                f"[SKIP] {name}: already running "
                f"(PID {existing})"
            )

            return False

        raise RuntimeError(
            f"{name}: managed process exists "
            "but is not ready"
        )

    if port_open(config["host"], config["port"]):

        raise RuntimeError(
            f"{name}: port {config['port']} "
            "is occupied by another process"
        )

    print(f"[START] {name}", flush=True)

    env = os.environ.copy()

    env["PYTHONUNBUFFERED"] = "1"

    with log_file(name).open("w") as log:

        process = subprocess.Popen(
            config["command"],
            cwd=ROOT,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True
        )

    identity = process_identity(process.pid)

    pid_file(name).write_text(
        json.dumps({
            "pid": process.pid,
            "start_time": identity
        })
    )

    deadline = (
        time.monotonic() + config["timeout"]
    )

    try:

        while time.monotonic() < deadline:

            if process.poll() is not None:

                raise RuntimeError(
                    f"{name} exited. "
                    f"Check {log_file(name)}"
                )

            if service_ready(name, config):

                print(
                    f"[OK] {name}: "
                    f"PID {process.pid} | "
                    f"port {config['port']}",
                    flush=True
                )

                return True

            time.sleep(2)

        raise RuntimeError(
            f"{name} startup timeout. "
            f"Check {log_file(name)}"
        )

    except BaseException:

        stop_service(name)
        raise


def stop_service(name):

    pid = managed_pid(name)

    if pid is None:

        print(f"[SKIP] {name}: not running")

        pid_file(name).unlink(missing_ok=True)

        return

    print(f"[STOP] {name}: PID {pid}")

    initial_signal = (
        signal.SIGINT
        if name == "spark"
        else signal.SIGTERM
    )

    try:

        os.killpg(pid, initial_signal)

    except ProcessLookupError:

        pid_file(name).unlink(missing_ok=True)
        return

    for _ in range(60):

        if managed_pid(name) is None:

            pid_file(name).unlink(missing_ok=True)

            print(f"[OK] {name}: stopped")

            return

        time.sleep(0.5)

    print(
        f"[WARNING] {name} did not stop gracefully. "
        "Sending SIGTERM."
    )

    if managed_pid(name) == pid:

        try:
            os.killpg(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

    for _ in range(20):

        if managed_pid(name) is None:

            pid_file(name).unlink(missing_ok=True)

            print(f"[OK] {name}: stopped")

            return

        time.sleep(0.5)

    raise RuntimeError(
        f"{name} is still running. "
        "Manual inspection required."
    )


def show_status(configs):

    print("=" * 65)
    print("SMARTROOM ANALYTICS - SERVICE STATUS")
    print("=" * 65)

    healthy = True

    for name, config in configs.items():

        pid = managed_pid(name)

        listening = port_open(
            config["host"],
            config["port"]
        )

        if pid and service_ready(name, config):
            status = "RUNNING"

        elif pid:
            status = "NOT READY"
            healthy = False

        elif listening:
            status = "UNMANAGED"
            healthy = False

        else:
            status = "STOPPED"
            healthy = False

        print(
            f"{name:<15} "
            f"{status:<12} "
            f"PID={str(pid or '-'):>6} "
            f"PORT={config['port']}"
        )

    print("=" * 65)

    return healthy


def start_all(configs):

    if shutil.which("socat") is None:
        raise RuntimeError("socat is not installed")

    storage = (
        ROOT / "runtime/kafka-data/meta.properties"
    )

    if not storage.exists():
        raise RuntimeError("Kafka storage is not initialized")

    if not (ROOT / "models/best_model").exists():
        raise RuntimeError("Trained model not found")

    started = []

    try:

        for name, config in configs.items():

            if start_service(name, config):
                started.append(name)

    except BaseException:

        for name in reversed(started):

            try:
                stop_service(name)
            except Exception as error:
                print(f"[WARNING] {error}")

        raise

    print()

    show_status(configs)

    ip = get_wsl_ip()

    print(f"\nDashboard: http://{ip}:8501")
    print(f"Spark UI:  http://{ip}:14040/jobs/")
    print(f"Logs:      {LOGS}")

    print("\nSUCCESS: All SmartRoom services started.")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "action",
        choices=["start", "stop", "status"]
    )

    args = parser.parse_args()

    configs = services()

    if args.action == "start":

        start_all(configs)

    elif args.action == "stop":

        for name in reversed(list(configs)):

            stop_service(name)

        print("\nSUCCESS: All managed services stopped.")

    else:

        show_status(configs)


if __name__ == "__main__":

    main()
