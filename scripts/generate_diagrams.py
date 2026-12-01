from pathlib import Path
from datetime import datetime

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from matplotlib.patches import (
    FancyBboxPatch,
    FancyArrowPatch
)


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "docs/diagrams"

OUTPUT.mkdir(parents=True, exist_ok=True)

NAVY = "#152C46"
BLUE = "#2563EB"
GREEN = "#059669"
PURPLE = "#7C3AED"
ORANGE = "#D97706"
GRAY = "#64748B"
LIGHT = "#F1F5F9"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "savefig.dpi": 300
})


def create_figure(title, subtitle, size=(13, 10)):

    fig, ax = plt.subplots(figsize=size)

    fig.patch.set_facecolor("white")

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    fig.suptitle(
        title,
        fontsize=23,
        fontweight="bold",
        color=NAVY,
        y=0.98
    )

    ax.text(
        50, 98,
        subtitle,
        ha="center",
        color=GRAY,
        fontsize=11
    )

    return fig, ax


def node(ax, x, y, width, height, title,
         subtitle="", color=BLUE):

    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.5,rounding_size=1.5",
        facecolor=LIGHT,
        edgecolor=color,
        linewidth=1.8
    )

    ax.add_patch(patch)

    ax.text(
        x + width / 2,
        y + height * 0.65,
        title,
        ha="center",
        va="center",
        fontweight="bold",
        fontsize=11,
        color=NAVY
    )

    ax.text(
        x + width / 2,
        y + height * 0.27,
        subtitle,
        ha="center",
        va="center",
        fontsize=9,
        color=GRAY
    )


def arrow(ax, start, end, color=GRAY,
          label=None, dashed=False):

    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=15,
        linewidth=1.5,
        color=color,
        linestyle="--" if dashed else "-"
    )

    ax.add_patch(patch)

    if label:

        ax.text(
            (start[0] + end[0]) / 2,
            (start[1] + end[1]) / 2 + 1,
            label,
            fontsize=8,
            color=color,
            ha="center",
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "pad": 1
            }
        )


def save(fig, name):

    path = OUTPUT / name

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"[OK] {path.name}")


# ==========================================
# 1. SYSTEM ARCHITECTURE
# ==========================================

def architecture_diagram():

    fig, ax = create_figure(
        "SmartRoom Analytics",
        "End-to-End Streaming System Architecture"
    )

    node(
        ax, 32, 83, 36, 10,
        "UCI Occupancy Dataset",
        "20,560 historical observations",
        GRAY
    )

    node(
        ax, 5, 66, 37, 11,
        "Offline Model Training",
        "Spark MLlib | 8,143 records",
        PURPLE
    )

    node(
        ax, 58, 66, 37, 11,
        "Python Kafka Producer",
        "JSON events | Configurable replay",
        BLUE
    )

    node(
        ax, 58, 49, 37, 11,
        "Apache Kafka 3.9.1",
        "KRaft | 1 broker | 3 partitions",
        ORANGE
    )

    node(
        ax, 58, 32, 37, 11,
        "Spark Structured Streaming",
        "Validation | 5-second trigger",
        ORANGE
    )

    node(
        ax, 5, 32, 37, 11,
        "Saved Random Forest Pipeline",
        "Imputer | Assembler | Classifier",
        PURPLE
    )

    node(
        ax, 5, 15, 37, 11,
        "Checkpoint Storage",
        "Offsets and commit metadata",
        GRAY
    )

    node(
        ax, 58, 15, 37, 11,
        "Apache Parquet",
        "Committed prediction batches",
        GREEN
    )

    node(
        ax, 58, 0, 37, 9,
        "Streamlit Dashboard",
        "Live analytics | Port 8501",
        GREEN
    )

    node(
        ax, 5, 0, 37, 9,
        "Batch Metrics",
        "Latency | Throughput | Accuracy",
        GRAY
    )

    arrow(ax, (40, 83), (23.5, 77))
    arrow(ax, (60, 83), (76.5, 77))

    arrow(ax, (23.5, 66), (23.5, 43))
    arrow(ax, (76.5, 66), (76.5, 60))
    arrow(ax, (76.5, 49), (76.5, 43))

    arrow(ax, (42, 37.5), (58, 37.5))

    arrow(ax, (58, 33), (42, 23))

    arrow(ax, (76.5, 32), (76.5, 26))

    arrow(ax, (76.5, 15), (76.5, 9))
    arrow(ax, (42, 4.5), (58, 4.5))

    ax.plot(
        [58, 49, 49],
        [35, 35, 12],
        color=GRAY,
        linewidth=1.2
    )

    arrow(ax, (49, 12), (23.5, 9))

    save(fig, "system_architecture.png")


# ==========================================
# 2. SEQUENCE DIAGRAM
# ==========================================

def sequence_diagram():

    fig, ax = create_figure(
        "Streaming Event Lifecycle",
        "Sensor Event Processing Sequence",
        size=(15, 11)
    )

    participants = [
        "Producer",
        "Kafka",
        "Spark",
        "MLlib",
        "Parquet",
        "Dashboard"
    ]

    positions = [8, 25, 42, 59, 76, 92]

    for x, name in zip(positions, participants):

        node(
            ax, x - 7, 85, 14, 8,
            name, "", BLUE
        )

        ax.plot(
            [x, x],
            [5, 85],
            linestyle="--",
            linewidth=1,
            color="#CBD5E1"
        )

    steps = [
        (0, 1, 79, "Publish JSON event", False),
        (1, 0, 72, "Acknowledgment", True),
        (2, 1, 65, "Read micro-batch", False),
        (1, 2, 58, "Sensor events", True),
        (2, 3, 44, "Valid sensor features", False),
        (3, 2, 37, "Prediction + probability", True),
        (2, 4, 30, "Write prediction batch", False),
        (4, 2, 23, "Write successful", True),
        (5, 4, 12, "Read committed results", False),
        (4, 5, 5, "Prediction data", True)
    ]

    for source, target, y, label, dashed in steps:

        arrow(
            ax,
            (positions[source], y),
            (positions[target], y),
            label=label,
            dashed=dashed
        )

    ax.text(
        42, 51,
        "Parse and validate\nReject invalid events",
        ha="center",
        va="center",
        color=NAVY,
        fontsize=9,
        bbox={
            "boxstyle": "round,pad=0.4",
            "facecolor": LIGHT,
            "edgecolor": ORANGE
        }
    )

    ax.text(
        42, 17,
        "Commit checkpoint",
        ha="center",
        fontsize=9,
        color=GREEN,
        bbox={
            "facecolor": "white",
            "edgecolor": GREEN,
            "pad": 4
        }
    )

    save(fig, "sequence_diagram.png")


# ==========================================
# 3. MACHINE LEARNING PIPELINE
# ==========================================

def ml_pipeline_diagram():

    fig, ax = create_figure(
        "Machine Learning Pipeline",
        "Chronological Training, Model Selection and Evaluation"
    )

    node(
        ax, 30, 84, 40, 9,
        "Historical Training Data",
        "8,143 records",
        GRAY
    )

    node(
        ax, 5, 67, 40, 10,
        "Training Subset",
        "6,514 records",
        BLUE
    )

    node(
        ax, 55, 67, 40, 10,
        "Validation Subset",
        "1,629 records",
        BLUE
    )

    node(
        ax, 5, 49, 40, 11,
        "Logistic Regression",
        "Validation F1 = 0.8985",
        PURPLE
    )

    node(
        ax, 55, 49, 40, 11,
        "Random Forest",
        "Validation F1 = 0.9915",
        PURPLE
    )

    node(
        ax, 30, 34, 40, 9,
        "Select Random Forest",
        "Occupied F1 followed by ROC-AUC",
        GREEN
    )

    node(
        ax, 30, 19, 40, 9,
        "Retrain and Save Pipeline",
        "All 8,143 historical records",
        GREEN
    )

    node(
        ax, 5, 2, 40, 10,
        "Independent Test",
        "2,665 records | Accuracy 93.32%",
        BLUE
    )

    node(
        ax, 55, 2, 40, 10,
        "Full Streaming Replay",
        "9,752 records | Accuracy 95.84%",
        GREEN
    )

    arrow(ax, (40, 84), (25, 77))
    arrow(ax, (60, 84), (75, 77))

    arrow(ax, (25, 67), (25, 60))
    arrow(ax, (40, 67), (60, 60))

    arrow(
        ax, (65, 67), (40, 60),
        dashed=True
    )

    arrow(
        ax, (75, 67), (75, 60),
        dashed=True
    )

    arrow(ax, (25, 49), (40, 43))
    arrow(ax, (75, 49), (60, 43))

    arrow(ax, (50, 34), (50, 28))

    arrow(ax, (40, 19), (25, 12))
    arrow(ax, (60, 19), (75, 12))

    save(fig, "ml_pipeline.png")


# ==========================================
# 4. PROJECT TIMELINE
# ==========================================

def gantt_chart():

    tasks = [
        ("Development Environment", "2026-11-29"),
        ("Dataset Validation", "2026-11-29"),
        ("Exploratory Data Analysis", "2026-11-30"),
        ("Data Preparation", "2026-11-30"),
        ("Machine Learning Training", "2026-11-30"),
        ("Independent Model Evaluation", "2026-11-30"),
        ("Kafka Configuration", "2026-11-30"),
        ("Kafka Producer", "2026-11-30"),
        ("Spark Kafka Integration", "2026-12-02"),
        ("Streaming and Storage", "2026-12-02"),
        ("Live Dashboard", "2026-12-02"),
        ("Service Management", "2026-12-02"),
        ("Performance and Reliability", "2026-12-02"),
        ("README Documentation", "2026-12-02")
    ]

    fig, ax = plt.subplots(
        figsize=(13, 8)
    )

    dates = [
        datetime.fromisoformat(day)
        for _, day in tasks
    ]

    colors = []

    for _, day in tasks:

        if day == "2026-11-29":
            colors.append(GRAY)

        elif day == "2026-11-30":
            colors.append(BLUE)

        else:
            colors.append(GREEN)

    for index, date in enumerate(dates):

        ax.barh(
            index,
            0.85,
            left=mdates.date2num(date),
            height=0.62,
            color=colors[index]
        )

    ax.set_yticks(range(len(tasks)))

    ax.set_yticklabels([
        name for name, _ in tasks
    ])

    ax.invert_yaxis()

    ax.xaxis.set_major_locator(
        mdates.DayLocator()
    )

    ax.xaxis.set_major_formatter(
        mdates.DateFormatter("%d %b")
    )

    ax.set_xlim(
        mdates.date2num(datetime(2026, 11, 29)),
        mdates.date2num(datetime(2026, 12, 3))
    )

    ax.grid(
        axis="x",
        alpha=0.25
    )

    ax.set_axisbelow(True)

    ax.set_title(
        "SmartRoom Analytics - Project Timeline",
        fontsize=21,
        fontweight="bold",
        color=NAVY,
        pad=25
    )

    ax.set_xlabel(
        "Recorded completion date (Git commit history)"
    )

    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.text(
        0.5, 0.01,
        "Bars represent recorded completion days, "
        "not measured task durations. "
        "Final report and submission are not yet completed.",
        ha="center",
        fontsize=9,
        color=GRAY
    )

    fig.tight_layout(rect=[0, 0.04, 1, 1])

    save(fig, "gantt_chart.png")


if __name__ == "__main__":

    print("=" * 60)
    print("SMARTROOM - DOCUMENTATION DIAGRAM GENERATOR")
    print("=" * 60)

    architecture_diagram()

    sequence_diagram()

    ml_pipeline_diagram()

    gantt_chart()

    print()
    print("SUCCESS: All documentation diagrams generated.")
    print(f"Output directory: {OUTPUT}")
