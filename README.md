# SmartRoom Analytics

### Real-Time Room Occupancy Detection and Sensor Analytics

![Python](https://img.shields.io/badge/Python-3.12.3-blue)
![Apache Kafka](https://img.shields.io/badge/Apache%20Kafka-3.9.1-black)
![Apache Spark](https://img.shields.io/badge/Apache%20Spark-3.5.7-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.45.1-red)
![Platform](https://img.shields.io/badge/Platform-WSL2%20Ubuntu-purple)
![Status](https://img.shields.io/badge/Status-Development%20Complete-green)

## 1. Project Overview

SmartRoom Analytics is an end-to-end streaming data
analytics platform designed to detect room occupancy
using environmental sensor measurements.

The system combines Apache Kafka, Apache Spark Structured
Streaming, Spark MLlib, Apache Parquet, and Streamlit
to provide real-time machine learning inference,
sensor analytics, and system performance monitoring.

Historical sensor measurements are replayed as streaming
events to simulate a real-time IoT environment.

This project was developed as an individual Data Analytics
course project at Sakarya University.

## 2. Project Objectives

- Build an end-to-end streaming data pipeline.
- Perform exploratory data analysis on environmental
  sensor measurements.
- Train and compare machine learning classification models.
- Integrate a trained MLlib pipeline with Spark
  Structured Streaming.
- Generate real-time occupancy predictions.
- Store prediction results in Apache Parquet format.
- Implement checkpoint-based recovery.
- Visualize sensor data and predictions through a live dashboard.
- Evaluate classification accuracy, latency, throughput,
  resource consumption, and system reliability.

## 3. System Architecture

```mermaid
flowchart TD
    A[UCI Occupancy Detection Dataset]
    B[Python Kafka Producer]
    C[Apache Kafka - KRaft Broker]
    D[Spark Structured Streaming]
    E[JSON Parsing and Data Validation]
    F[Random Forest MLlib Pipeline]
    G[Apache Parquet Storage]
    H[Streamlit Analytics Dashboard]
    I[Checkpoint Management]
    J[Batch Performance Metrics]
    K[Offline Model Training]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
    D --> I
    F --> J
    J --> H
    A --> K
    K --> F
```

### Architecture Characteristics

- Single Kafka broker using KRaft mode
- Three Kafka topic partitions
- Replication factor of one
- Spark local execution mode with two processing threads
- Five-second micro-batch trigger interval
- Maximum 500 Kafka offsets per trigger
- Persistent Parquet prediction storage
- Checkpoint-based streaming recovery
- Automatic dashboard refresh every five seconds

## 4. Dataset

The project uses the Occupancy Detection dataset
from the UCI Machine Learning Repository.

Dataset source:
https://archive.ics.uci.edu/dataset/357/occupancy-detection

The dataset contains 20,560 historical observations
of indoor environmental conditions.

### Input Features

| Feature | Description | Unit |
|---|---|---|
| Temperature | Indoor air temperature | Celsius |
| Humidity | Relative humidity | Percentage |
| Light | Light intensity | Lux |
| CO2 | Carbon dioxide concentration | ppm |
| HumidityRatio | Humidity ratio | kg/kg |

### Target Variable

| Value | Meaning |
|---|---|
| 0 | Empty room |
| 1 | Occupied room |

### Dataset Partitioning

| Dataset | Records | Empty | Occupied |
|---|---:|---:|---:|
| Training | 6,514 | 5,373 | 1,141 |
| Validation | 1,629 | 1,041 | 588 |
| Independent Test | 2,665 | 1,693 | 972 |
| Streaming Replay | 9,752 | 7,703 | 2,049 |
| Total | 20,560 | 15,810 | 4,750 |

The original training dataset was divided chronologically
into training and validation subsets.

The independent test and streaming datasets were preserved
separately from model selection and training.

## 5. Exploratory Data Analysis

Exploratory data analysis includes:

- Dataset quality validation
- Missing value and duplicate detection
- Class distribution analysis
- Descriptive statistics
- Feature distribution analysis
- Correlation analysis
- Outlier detection
- Sensor time-series visualization

### Feature Correlation

![Correlation Matrix](output/eda/03_correlation_matrix.png)

Light intensity and CO2 concentration were identified
as the strongest occupancy-related features.

## 6. Machine Learning Methodology

Two Spark MLlib classification models were evaluated:

1. Logistic Regression
2. Random Forest

The model selection criterion was the occupied-class
F1-score, followed by ROC-AUC.

### Validation Results

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 92.76% | 99.39% |
| Precision | 90.94% | 98.98% |
| Recall | 88.78% | 99.32% |
| F1-score | 89.85% | 99.15% |
| ROC-AUC | 0.9879 | 0.9992 |

Random Forest was selected as the final model.

The selected pipeline was retrained on the complete
historical training dataset containing 8,143 records.

### Final MLlib Pipeline

```mermaid
flowchart LR
    A[Sensor Features] --> B[Median Imputer]
    B --> C[VectorAssembler]
    C --> D[Random Forest]
    D --> E[Occupancy Prediction]
    D --> F[Occupancy Probability]
```

### Random Forest Configuration

- Number of trees: 50
- Maximum tree depth: 8
- Random seed: 42

The final trained model is stored in:

`models/best_model/`

### Feature Importance

![Feature Importance](output/evaluation/05_feature_importance.png)

| Feature | Importance |
|---|---:|
| Light | 64.63% |
| CO2 | 25.31% |
| Temperature | 6.81% |
| Humidity | 2.09% |
| HumidityRatio | 1.16% |

## 7. Model Evaluation

The final model was evaluated using an independent
test dataset and a complete streaming dataset replay.

| Metric | Independent Test | Full Streaming Replay |
|---|---:|---:|
| Records | 2,665 | 9,752 |
| Accuracy | 93.32% | 95.84% |
| Precision | 94.61% | 88.66% |
| Recall | 86.63% | 91.95% |
| F1-score | 90.44% | 90.27% |
| ROC-AUC | 0.9881 | 0.9911 |
| Average Precision | 0.9715 | 0.9589 |

Precision, recall, and F1-score refer to the occupied
class unless otherwise specified.

### Performance Comparison

![Model Performance](output/performance/04_model_performance_comparison.png)

### Full Streaming Confusion Matrix

![Confusion Matrix](output/performance/01_full_confusion_matrix.png)

The full streaming experiment produced 9,346 correct
predictions and 406 incorrect predictions.

### ROC Curve

![ROC Curve](output/performance/02_full_roc_curve.png)

## 8. Real-Time Analytics Dashboard

The Streamlit dashboard provides five main modules.

### Overview

- Latest predicted room status
- Occupancy probability
- Current environmental measurements
- Occupancy prediction timeline
- Predicted occupancy distribution

![Dashboard Overview](docs/screenshots/10_live_dashboard_overview.png)

### Sensor Analytics

- Temperature time-series
- Relative humidity time-series
- Light intensity time-series
- CO2 concentration time-series
- Humidity ratio time-series
- Descriptive statistics
- Correlation matrix

![Sensor Analytics](docs/screenshots/11_live_sensor_transitions.png)

### Model Performance

- Accuracy, precision, recall, and F1-score
- Streaming confusion matrix
- Independent offline evaluation
- Baseline comparison

![Model Performance](docs/screenshots/12_live_model_performance.png)

### Streaming Performance

- Event latency
- Micro-batch processing duration
- Processing throughput
- Processed event counts
- Duplicate event detection

![Streaming Performance](docs/screenshots/08_dashboard_streaming_performance.png)

### Event Explorer

- Sensor event inspection
- Prediction filtering
- Kafka partition and offset information
- CSV export
- Producer run selection

![Event Explorer](docs/screenshots/09_dashboard_event_explorer.png)

## 9. Streaming Performance Results

The full dataset experiment replayed 9,752 sensor
records using a producer interval of 0.05 seconds.

### Throughput and Latency

| Metric | Result |
|---|---:|
| Full replay records | 9,752 |
| Producer duration | 504.21 seconds |
| Producer throughput | 19.34 events/sec |
| Active batch processing throughput | 181.87 events/sec |
| Replay-to-last-processing throughput | 17.63 events/sec |
| Full replay data batches | 111 |
| Mean event latency | 2,931.42 ms |
| Median event latency | 2,878.94 ms |
| P95 event latency | 5,439.01 ms |
| P99 event latency | 7,333.87 ms |
| Maximum event latency | 8,163.63 ms |
| Mean batch processing duration | 483.08 ms |
| Maximum batch processing duration | 3,529.30 ms |
| Active batch durations exceeding 5 seconds | 0 |

![Latency Distribution](output/performance/05_latency_distribution.png)

![Batch Duration](output/performance/06_batch_processing_duration.png)

![Throughput](output/performance/07_streaming_throughput.png)

Active batch throughput excludes idle intervals between
micro-batches. It is not a measurement of the maximum
sustainable system throughput.

Event latency measures producer send time to Spark
processing time. Browser rendering delay is not included.

## 10. Resource Consumption

### Experimental Environment

- Operating system: Ubuntu 24.04 LTS on WSL2
- Host platform: Windows
- Processor: AMD Ryzen 7 7840HS
- Logical CPUs available to WSL: 16
- Available WSL memory capacity: approximately 7.4 GiB

### Active Replay Resource Usage

| Metric | Result |
|---|---:|
| Average CPU utilization | 2.70% |
| Peak sampled CPU utilization | 32.75% |
| Average RAM utilization | 41.04% |
| Peak sampled RAM utilization | 46.24% |
| Swap usage | 0 MiB |
| Peak Kafka main-process RSS | 481.42 MiB |
| Peak Spark JVM RSS | 1,680.14 MiB |
| Peak Dashboard main-process RSS | 289.05 MiB |

![CPU Usage](output/performance/08_cpu_usage.png)

![Memory Usage](output/performance/09_memory_usage.png)

![Service Memory](output/performance/10_service_memory.png)

Resource monitoring was performed at approximately
two-second intervals. Main-process RSS measurements
do not include all descendant processes.

## 11. Reliability and Data Integrity

The following scenarios were tested successfully:

- Kafka producer message delivery
- Spark Kafka connector integration
- Streaming inference
- Parquet storage integrity
- Source data consistency
- Duplicate event prevention
- Controlled checkpoint recovery
- Automatic service startup
- Duplicate startup prevention
- Automatic service shutdown
- Full system restart
- Checkpoint retention
- Full dataset replay
- Invalid JSON message rejection
- Missing metadata rejection

### Cumulative System Results

| Metric | Result |
|---|---:|
| Valid stored predictions | 10,082 |
| Unique event identifiers | 10,082 |
| Producer runs | 4 |
| Data micro-batches | 130 |
| Missing valid events | 0 |
| Duplicate events | 0 |
| Duplicate Kafka offsets | 0 |
| Intentionally invalid messages | 3 |
| Rejected invalid messages | 3 |
| Latest committed batch | 131 |

The invalid-message test did not generate additional
predictions or interrupt the running services.

## 12. Technologies

| Technology | Version |
|---|---|
| Python | 3.12.3 |
| Java | OpenJDK 17 |
| Apache Kafka | 3.9.1 |
| Apache Spark / PySpark | 3.5.7 |
| NumPy | 1.26.4 |
| Pandas | 2.2.3 |
| Kafka Python | 2.2.15 |
| Streamlit | 1.45.1 |
| Plotly | 6.1.2 |
| PyArrow | 19.0.1 |
| Scikit-learn | 1.6.1 |
| Matplotlib | 3.10.3 |
| Seaborn | 0.13.2 |

## 13. Repository Structure

```text
smartroom-analytics/
├── .streamlit/
├── config/
│   ├── kafka.properties
│   └── ivysettings.xml
├── data/
│   ├── raw/
│   └── processed/
├── docs/
│   ├── diagrams/
│   └── screenshots/
├── models/
│   ├── best_model/
│   ├── logistic_regression/
│   └── random_forest/
├── output/
│   ├── eda/
│   ├── evaluation/
│   ├── metrics/
│   ├── performance/
│   └── predictions/
├── scripts/
├── src/
├── tests/
├── checkpoints/
├── runtime/
├── start-all.sh
├── stop-all.sh
├── check-services.sh
├── requirements.txt
└── README.md
```

Raw datasets, processed datasets, virtual environments,
runtime data, streaming checkpoints, and generated
Parquet predictions are excluded from version control.

## 14. Installation

### Prerequisites

- Ubuntu 24.04 or WSL2 Ubuntu
- Python 3.12
- OpenJDK 17
- Apache Kafka 3.9.1 distribution
- Git
- Internet access for initial dependency resolution

### Clone the Repository

```bash
git clone https://github.com/EzgiYz/smartroom-analytics.git
cd smartroom-analytics
```

Repository access is required if the repository is private.

### Install System Dependencies

```bash
sudo apt update

sudo apt install -y \
    openjdk-17-jdk \
    python3 \
    python3-venv \
    curl \
    unzip \
    socat \
    git
```

### Create the Python Environment

```bash
python3 -m venv .venv

source .venv/bin/activate

python -m pip install --upgrade pip

pip install -r requirements.txt
```

### Configure Kafka

Install the Apache Kafka 3.9.1 binary distribution.

Official archive:

https://archive.apache.org/dist/kafka/3.9.1/

Set KAFKA_HOME to the installation directory:

```bash
export KAFKA_HOME="$HOME/kafka_2.13-3.9.1"

source scripts/env.sh
```

The original development environment uses an existing
Kafka installation under:

`$HOME/big-data-project3/kafka`

KAFKA_HOME must be adjusted when using a different
installation directory.

### Download the Dataset

```bash
mkdir -p data/raw data/processed

curl -L \
    "https://archive.ics.uci.edu/static/public/357/occupancy+detection.zip" \
    -o data/raw/occupancy-detection.zip

unzip -o data/raw/occupancy-detection.zip \
    -d data/raw
```

### Validate and Prepare the Dataset

```bash
python tests/test_dataset.py

python src/prepare_data.py
```

### Train and Evaluate the Models

A trained Random Forest model is included in the repository.

To reproduce the machine learning experiments:

```bash
python src/data_analysis.py

python src/train_model.py

python src/evaluate_model.py
```

Do not retrain or replace the model while the streaming
consumer is running.

### Initialize Kafka Storage

```bash
./scripts/init_kafka.sh
```

The initialization script skips storage formatting
when the storage metadata already exists.

### Create Kafka Topics

For the first installation, start Kafka in a terminal:

```bash
./scripts/start_kafka.sh
```

In another terminal:

```bash
source .venv/bin/activate
source scripts/env.sh

kafka-topics.sh \
    --bootstrap-server "$KAFKA_BOOTSTRAP_SERVERS" \
    --create \
    --if-not-exists \
    --topic "$KAFKA_TOPIC" \
    --partitions 3 \
    --replication-factor 1

kafka-topics.sh \
    --bootstrap-server "$KAFKA_BOOTSTRAP_SERVERS" \
    --create \
    --if-not-exists \
    --topic "$KAFKA_TEST_TOPIC" \
    --partitions 1 \
    --replication-factor 1
```

Stop the manually started Kafka broker using Ctrl+C
before starting the automated service manager.

The first Spark startup may require downloading the
Kafka connector and its dependencies from Maven Central.

## 15. Running the Application

Activate the environment and configure KAFKA_HOME
if necessary:

```bash
source .venv/bin/activate

export KAFKA_HOME="$HOME/kafka_2.13-3.9.1"
```

Use the actual Kafka installation path.

### Start All Services

```bash
./start-all.sh
```

### Check Service Status

```bash
./check-services.sh
```

### Start a Sensor Replay

For a small demonstration:

```bash
python -u src/producer.py \
    --limit 300 \
    --interval 0.2
```

For a complete dataset replay:

```bash
python -u src/producer.py \
    --limit 0 \
    --interval 0.05
```

Each producer execution creates a new run identifier.
Existing predictions are preserved.

### Access the Dashboard

The service manager prints the Dashboard and Spark UI
addresses after startup.

| Service | Address |
|---|---|
| Dashboard | http://WSL_IP:8501 |
| Spark Web UI | http://WSL_IP:14040/jobs/ |
| Kafka Broker | 127.0.0.1:19092 |

Find the current WSL address using:

```bash
hostname -I
```

The WSL address may change after a system restart.

### Stop All Services

```bash
./stop-all.sh
```

Stopping the services preserves Kafka data, streaming
checkpoints, and stored predictions.

## 16. Testing

### Environment Validation

```bash
python tests/test_environment.py
```

### Dataset Validation

```bash
python tests/test_dataset.py
```

### Spark Validation

```bash
python tests/test_spark.py
```

### Storage Integrity Validation

```bash
python tests/test_storage.py \
    --expected-records 10082 \
    --expected-runs 4
```

The expected record and run counts above correspond
to the completed experimental session.

For a new installation, adjust these values to match
the actual number of successfully processed records
and producer runs.

### Resource Monitoring

```bash
python -u scripts/monitor_resources.py \
    --interval 2
```

Stop resource monitoring with Ctrl+C after the experiment.

### Performance Analysis

```bash
python src/analyze_performance.py
```

The performance analysis script currently reproduces
the documented experimental session. It expects the
recorded 10,082 predictions, the complete 9,752-record
replay, and its associated resource-monitoring data.

For a different experiment, update the relevant
assumptions before running the analysis.

## 17. Limitations

- The system uses historical sensor replay rather than
  a physical IoT sensor network.
- Kafka runs with a single broker and replication factor one.
- The single-room partition key directs the evaluated
  sensor events to one partition.
- Spark operates in local mode rather than a distributed cluster.
- The reported throughput does not represent maximum
  sustainable system capacity.
- Checkpoint recovery was tested using controlled restarts.
- Abrupt machine failure and distributed fault tolerance
  were not evaluated.
- Invalid messages are counted and rejected but are not
  stored in a dedicated dead-letter queue.
- Dashboard browser-rendering latency was not measured.
- HTTP access is intended for a local development environment.
- Fresh installation on a separate computer has not yet
  been independently validated.

## 18. Future Work

- Integration with physical IoT sensors
- Multi-room occupancy monitoring
- Multi-broker Kafka deployment
- Distributed Spark execution
- Dedicated dead-letter queue
- Automated model retraining
- Model drift monitoring
- Authentication and HTTPS configuration
- Cloud deployment
- Additional load and fault-tolerance experiments

## 19. References

- UCI Occupancy Detection Dataset:
  https://archive.ics.uci.edu/dataset/357/occupancy-detection

- Apache Kafka Documentation:
  https://kafka.apache.org/documentation/

- Apache Spark 3.5.7 Documentation:
  https://spark.apache.org/docs/3.5.7/

- Spark MLlib:
  https://spark.apache.org/docs/3.5.7/ml-guide.html

- Streamlit Documentation:
  https://docs.streamlit.io/

- Apache Parquet:
  https://parquet.apache.org/

- Plotly Python Documentation:
  https://plotly.com/python/

## 20. Academic Context

Developed as an individual academic project for the
Data Analytics course at Sakarya University,
Department of Software Engineering.

Development period: November–December 2026.

---

SmartRoom Analytics — Real-Time Occupancy Intelligence
