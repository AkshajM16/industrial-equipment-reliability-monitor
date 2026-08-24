# Industrial Equipment Reliability Monitor

A machine-learning project for detecting abnormal behavior in industrial air-compressor telemetry. It analyzes the [MetroPT-3 dataset](https://archive.ics.uci.edu/dataset/791/metropt+3+dataset), combines a statistical z-score detector with Isolation Forest, groups nearby anomalies into incidents, and identifies the sensor readings that contributed most to each alert.

A lightweight Flask dashboard displays summary statistics, the highest-scoring anomalies, grouped incidents, and a sensor chart around the strongest anomaly.

## Approach

- Resample approximately 1.5 million telemetry readings into one-minute observations.
- Analyze seven pressure, temperature, and motor-current sensors.
- Flag values more than three standard deviations from a sensor's average.
- Train Isolation Forest on the first month of chronological data.
- Treat an observation as anomalous when either detector flags it.
- Group anomaly points occurring within five minutes into one incident.

The current analysis produces 253,371 observations, 30,460 anomaly points, and 8,609 incidents. It detects anomalies within all four failure periods documented with the dataset.

## Run locally

Download `MetroPT3(AirCompressor).csv` from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/791/metropt+3+dataset) and place it in the `data/` directory.

```bash
pip install -r requirements.txt
python analyze.py
python app.py
```

Open `http://127.0.0.1:5000`.

The analysis generates CSV results and a PNG visualization in `output/` before the dashboard starts.

## Limitations

MetroPT-3 contains only four documented failure periods. Detected anomalies are unusual measurements rather than confirmed failures, and contributing signals indicate correlation rather than root cause.
