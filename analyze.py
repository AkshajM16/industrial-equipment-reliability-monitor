from datetime import timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import IsolationForest

plt.switch_backend("Agg")


DATA_PATH = Path("data/MetroPT3(AirCompressor).csv")
OUTPUT_DIR = Path("output")

SENSOR_COLUMNS = [
    "TP2",
    "TP3",
    "H1",
    "DV_pressure",
    "Reservoirs",
    "Oil_temperature",
    "Motor_current",
]

SENSOR_LABELS = {
    "TP2": "Compressor pressure (TP2)",
    "TP3": "Panel pressure (TP3)",
    "H1": "Pressure drop (H1)",
    "DV_pressure": "Dryer pressure drop",
    "Reservoirs": "Reservoir pressure",
    "Oil_temperature": "Oil temperature",
    "Motor_current": "Motor current",
}

# The first month is before the documented failure periods and is used as
# the simple normal reference for both detectors.
TRAINING_END = pd.Timestamp("2020-03-01 00:00:00")
RESAMPLE_INTERVAL = "1min"
Z_SCORE_THRESHOLD = 3.0
INCIDENT_GAP_MINUTES = 5

FAILURE_PERIODS = [
    ("2020-04-18 00:00:00", "2020-04-18 23:59:59"),
    ("2020-05-29 23:30:00", "2020-05-30 06:00:00"),
    ("2020-06-05 10:00:00", "2020-06-07 14:30:00"),
    ("2020-07-15 14:30:00", "2020-07-15 19:00:00"),
]


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. See README.md for the download link."
        )

    columns = ["timestamp", *SENSOR_COLUMNS]
    return pd.read_csv(DATA_PATH, usecols=columns)


def prepare_data(raw_data):
    data = raw_data.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")

    for sensor in SENSOR_COLUMNS:
        data[sensor] = pd.to_numeric(data[sensor], errors="coerce")

    data = data.dropna(subset=["timestamp"])
    data = data.sort_values("timestamp").drop_duplicates("timestamp")

    # The source has about 1.5 million rows at roughly ten-second intervals.
    # One-minute medians make the project much faster to run on a laptop.
    data = (
        data.set_index("timestamp")[SENSOR_COLUMNS].resample(RESAMPLE_INTERVAL).median()
    )

    # Fill only short gaps. Longer gaps are removed rather than inventing a
    # long stretch of sensor readings.
    data = data.interpolate(limit=2).dropna().reset_index()
    return data


def get_normal_training_data(data):
    training_data = data[data["timestamp"] < TRAINING_END]
    if training_data.empty:
        raise ValueError("No observations were found before the training cutoff.")
    return training_data


def calculate_statistical_anomalies(data):
    result = data.copy()
    sensor_mean = data[SENSOR_COLUMNS].mean()
    sensor_std = data[SENSOR_COLUMNS].std(ddof=0).replace(0, 1)

    # This baseline describes deviation from the overall dataset. Keeping it
    # separate from model training makes the comparison easy to explain.
    z_scores = (result[SENSOR_COLUMNS] - sensor_mean) / sensor_std

    for sensor in SENSOR_COLUMNS:
        result[f"{sensor}_z"] = z_scores[sensor]

    result["max_statistical_score"] = z_scores.abs().max(axis=1)
    result["statistical_anomaly"] = result["max_statistical_score"] > Z_SCORE_THRESHOLD
    return result


def train_isolation_forest(data, training_data):
    # Isolation Forest learns only from the earliest chronological portion.
    # A 1% contamination value keeps the example simple and reproducible.
    model = IsolationForest(
        n_estimators=100,
        contamination=0.01,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(training_data[SENSOR_COLUMNS])

    result = data.copy()
    result["ml_anomaly_score"] = -model.decision_function(result[SENSOR_COLUMNS])
    result["ml_anomaly"] = model.predict(result[SENSOR_COLUMNS]) == -1
    result["is_anomaly"] = result["statistical_anomaly"] | result["ml_anomaly"]
    return result


def calculate_feature_contributions(data):
    result = data.copy()
    result["top_contributing_signals"] = ""
    z_score_columns = [f"{sensor}_z" for sensor in SENSOR_COLUMNS]

    for index in result.index[result["is_anomaly"]]:
        scores = result.loc[index, z_score_columns].astype(float).abs()
        top_sensors = scores.nlargest(3)
        descriptions = []

        for column, score in top_sensors.items():
            sensor = column.removesuffix("_z")
            descriptions.append(f"{SENSOR_LABELS[sensor]}: {score:.1f}")

        result.at[index, "top_contributing_signals"] = "; ".join(descriptions)

    return result


def group_incidents(data):
    result = data.copy()
    anomalies = result[result["is_anomaly"]].copy()
    result["incident_id"] = pd.Series(pd.NA, index=result.index, dtype="Int64")

    if anomalies.empty:
        empty_columns = [
            "incident_id",
            "start_time",
            "end_time",
            "peak_anomaly_score",
            "top_contributing_signals",
            "number_of_anomalous_points",
        ]
        return result, pd.DataFrame(columns=empty_columns)

    # Group nearby anomaly points so one abnormal period is shown as a single
    # incident instead of dozens of separate alerts.
    incident_ids = []
    current_incident = 0
    previous_time = None
    maximum_gap = timedelta(minutes=INCIDENT_GAP_MINUTES)

    for timestamp in anomalies["timestamp"]:
        if previous_time is None or timestamp - previous_time > maximum_gap:
            current_incident += 1
        incident_ids.append(current_incident)
        previous_time = timestamp

    anomalies["incident_id"] = incident_ids
    result.loc[anomalies.index, "incident_id"] = incident_ids

    incident_rows = []
    for incident_id, points in anomalies.groupby("incident_id"):
        peak_index = points["max_statistical_score"].idxmax()
        incident_rows.append(
            {
                "incident_id": incident_id,
                "start_time": points["timestamp"].min(),
                "end_time": points["timestamp"].max(),
                "peak_anomaly_score": points["max_statistical_score"].max(),
                "top_contributing_signals": points.loc[
                    peak_index, "top_contributing_signals"
                ],
                "number_of_anomalous_points": len(points),
            }
        )

    return result, pd.DataFrame(incident_rows)


def create_anomaly_chart(data):
    anomalies = data[data["is_anomaly"]]
    if anomalies.empty:
        return

    peak_index = anomalies["max_statistical_score"].idxmax()
    peak_time = data.loc[peak_index, "timestamp"]
    window = data[
        data["timestamp"].between(
            peak_time - timedelta(hours=12),
            peak_time + timedelta(hours=12),
        )
    ]

    peak_z_scores = {
        sensor: abs(data.loc[peak_index, f"{sensor}_z"]) for sensor in SENSOR_COLUMNS
    }
    top_sensors = sorted(peak_z_scores, key=peak_z_scores.get, reverse=True)[:3]

    figure, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

    for sensor in top_sensors:
        axes[0].plot(
            window["timestamp"],
            window[f"{sensor}_z"],
            label=SENSOR_LABELS[sensor],
            linewidth=1,
        )

    axes[0].axhline(Z_SCORE_THRESHOLD, color="gray", linestyle="--", linewidth=1)
    axes[0].axhline(-Z_SCORE_THRESHOLD, color="gray", linestyle="--", linewidth=1)
    axes[0].set_ylabel("Z-score")
    axes[0].set_title("Most unusual sensors around the highest-scoring anomaly")
    axes[0].legend(loc="upper right")

    axes[1].plot(
        window["timestamp"],
        window["max_statistical_score"],
        color="#2d5f8b",
        linewidth=1,
        label="Maximum statistical score",
    )
    window_anomalies = window[window["is_anomaly"]]
    axes[1].scatter(
        window_anomalies["timestamp"],
        window_anomalies["max_statistical_score"],
        color="#b42318",
        s=16,
        label="Combined anomaly",
    )
    axes[1].axhline(Z_SCORE_THRESHOLD, color="gray", linestyle="--", linewidth=1)
    axes[1].set_ylabel("Absolute z-score")
    axes[1].set_xlabel("Time")
    axes[1].legend(loc="upper right")

    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "sensor_anomalies.png", dpi=140)
    plt.close(figure)


def save_results(data, incidents):
    OUTPUT_DIR.mkdir(exist_ok=True)
    output_columns = [
        "timestamp",
        *SENSOR_COLUMNS,
        "max_statistical_score",
        "statistical_anomaly",
        "ml_anomaly_score",
        "ml_anomaly",
        "is_anomaly",
        "incident_id",
        "top_contributing_signals",
    ]
    data[output_columns].to_csv(
        OUTPUT_DIR / "analysis_results.csv", index=False, float_format="%.5f"
    )
    incidents.to_csv(OUTPUT_DIR / "incidents.csv", index=False, float_format="%.5f")


def count_detected_failure_periods(data):
    detected = 0
    for start, end in FAILURE_PERIODS:
        inside_period = data["timestamp"].between(
            pd.Timestamp(start), pd.Timestamp(end)
        )
        if data.loc[inside_period, "is_anomaly"].any():
            detected += 1
    return detected


def main():
    raw_data = load_data()
    prepared_data = prepare_data(raw_data)
    training_data = get_normal_training_data(prepared_data)

    results = calculate_statistical_anomalies(prepared_data)
    results = train_isolation_forest(results, training_data)
    results = calculate_feature_contributions(results)
    results, incidents = group_incidents(results)

    OUTPUT_DIR.mkdir(exist_ok=True)
    create_anomaly_chart(results)
    save_results(results, incidents)

    anomalies = results[results["is_anomaly"]]
    detected_failures = count_detected_failure_periods(results)

    print(f"Rows analyzed: {len(results):,}")
    print(f"Anomalous observations: {len(anomalies):,}")
    print(f"Incidents detected: {len(incidents):,}")
    if not anomalies.empty:
        print(
            "Highest statistical anomaly score: "
            f"{anomalies['max_statistical_score'].max():.2f}"
        )
    print(
        "Known failure periods with detected anomalies: "
        f"{detected_failures}/{len(FAILURE_PERIODS)}"
    )


if __name__ == "__main__":
    main()
