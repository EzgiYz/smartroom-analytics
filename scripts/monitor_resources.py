from pathlib import Path
from datetime import datetime, timezone

import argparse
import csv
import json
import time


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "output/metrics/resource_usage.csv"

PID_DIR = ROOT / "runtime/service-manager/pids"


def read_cpu():

    values = Path("/proc/stat").read_text() \
        .splitlines()[0].split()[1:]

    values = list(map(int, values[:8]))

    total = sum(values)

    idle = values[3] + values[4]

    return total, idle


def read_memory():

    memory = {}

    for line in Path("/proc/meminfo").read_text().splitlines():

        key, value = line.split(":", 1)

        memory[key] = int(value.split()[0])

    total = memory["MemTotal"]

    available = memory["MemAvailable"]

    used = total - available

    swap_used = (
        memory["SwapTotal"]
        - memory["SwapFree"]
    )

    return {

        "memory_total_mb": total / 1024,

        "memory_used_mb": used / 1024,

        "memory_available_mb": available / 1024,

        "memory_usage_percent": used / total * 100,

        "swap_used_mb": swap_used / 1024

    }


def service_rss(service):

    pid_file = PID_DIR / f"{service}.json"

    if not pid_file.exists():
        return 0.0

    try:

        pid = json.loads(
            pid_file.read_text()
        )["pid"]

        status = Path(
            f"/proc/{pid}/status"
        ).read_text()

        for line in status.splitlines():

            if line.startswith("VmRSS:"):

                return int(
                    line.split()[1]
                ) / 1024

    except (OSError, ValueError, KeyError):

        return 0.0

    return 0.0


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--interval",
        type=float,
        default=2
    )

    args = parser.parse_args()

    if args.interval <= 0:
        parser.error("Interval must be positive")

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fields = [

        "timestamp",
        "elapsed_seconds",
        "cpu_usage_percent",

        "memory_total_mb",
        "memory_used_mb",
        "memory_available_mb",
        "memory_usage_percent",
        "swap_used_mb",

        "kafka_rss_mb",
        "spark_rss_mb",
        "dashboard_rss_mb"

    ]

    start = time.monotonic()

    previous_total, previous_idle = read_cpu()

    print("=" * 60)
    print("SMARTROOM - RESOURCE MONITOR")
    print("=" * 60)

    print(f"Interval: {args.interval} seconds")
    print(f"Output: {OUTPUT}")
    print("Press Ctrl+C to stop.")

    samples = 0

    with OUTPUT.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()

        try:

            while True:

                time.sleep(args.interval)

                total, idle = read_cpu()

                delta_total = total - previous_total

                delta_idle = idle - previous_idle

                cpu = (
                    100 * (1 - delta_idle / delta_total)
                    if delta_total > 0 else 0
                )

                previous_total = total
                previous_idle = idle

                row = {

                    "timestamp": datetime.now(
                        timezone.utc
                    ).isoformat(),

                    "elapsed_seconds": round(
                        time.monotonic() - start, 3
                    ),

                    "cpu_usage_percent": round(cpu, 3),

                    **read_memory(),

                    "kafka_rss_mb": service_rss("kafka"),

                    "spark_rss_mb": service_rss("spark"),

                    "dashboard_rss_mb": service_rss(
                        "dashboard"
                    )

                }

                writer.writerow(row)

                file.flush()

                samples += 1

                print(

                    f"[{samples:04d}] "

                    f"CPU={cpu:.2f}% | "

                    f"RAM={row['memory_usage_percent']:.2f}% | "

                    f"Kafka={row['kafka_rss_mb']:.1f} MB | "

                    f"Spark={row['spark_rss_mb']:.1f} MB | "

                    f"Dashboard={row['dashboard_rss_mb']:.1f} MB",

                    flush=True

                )

        except KeyboardInterrupt:

            print("\nResource monitoring stopped.")

    print(f"Total samples: {samples}")

    print(f"Report saved: {OUTPUT}")


if __name__ == "__main__":

    main()
