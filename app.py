from pathlib import Path

import pandas as pd
from flask import Flask, abort, render_template, send_file

app = Flask(__name__)

OUTPUT_DIR = Path(__file__).parent / "output"
RESULTS_PATH = OUTPUT_DIR / "analysis_results.csv"
INCIDENTS_PATH = OUTPUT_DIR / "incidents.csv"
CHART_PATH = OUTPUT_DIR / "sensor_anomalies.png"


def format_time(value):
    if pd.isna(value):
        return "None"
    return value.strftime("%Y-%m-%d %H:%M")


def load_dashboard_data():
    results = pd.read_csv(RESULTS_PATH, parse_dates=["timestamp"])
    incidents = pd.read_csv(INCIDENTS_PATH, parse_dates=["start_time", "end_time"])

    anomalies = results[results["is_anomaly"]].copy()
    highest_anomalies = anomalies.nlargest(50, "max_statistical_score")

    anomaly_rows = []
    for _, row in highest_anomalies.iterrows():
        primary_signal = row["top_contributing_signals"].split(";")[0]
        anomaly_rows.append(
            {
                "time": format_time(row["timestamp"]),
                "score": f"{row['max_statistical_score']:.2f}",
                "ml_score": f"{row['ml_anomaly_score']:.3f}",
                "statistical": "Yes" if row["statistical_anomaly"] else "No",
                "ml": "Yes" if row["ml_anomaly"] else "No",
                "primary_signal": primary_signal,
                "incident": int(row["incident_id"]),
            }
        )

    incident_rows = []
    highest_incidents = incidents.nlargest(100, "peak_anomaly_score")
    for _, row in highest_incidents.iterrows():
        incident_rows.append(
            {
                "id": int(row["incident_id"]),
                "start": format_time(row["start_time"]),
                "end": format_time(row["end_time"]),
                "peak_score": f"{row['peak_anomaly_score']:.2f}",
                "signals": row["top_contributing_signals"],
                "points": int(row["number_of_anomalous_points"]),
            }
        )

    summary = {
        "data_points": f"{len(results):,}",
        "anomalies": f"{len(anomalies):,}",
        "incidents": f"{len(incidents):,}",
        "most_recent": format_time(anomalies["timestamp"].max()),
        "start": format_time(results["timestamp"].min()),
        "end": format_time(results["timestamp"].max()),
        "statistical_count": f"{int(results['statistical_anomaly'].sum()):,}",
        "ml_count": f"{int(results['ml_anomaly'].sum()):,}",
        "both_count": f"{int((results['statistical_anomaly'] & results['ml_anomaly']).sum()):,}",
    }
    return summary, anomaly_rows, incident_rows


@app.route("/")
def index():
    if not RESULTS_PATH.exists() or not INCIDENTS_PATH.exists():
        return render_template("index.html", ready=False)

    summary, anomalies, incidents = load_dashboard_data()
    return render_template(
        "index.html",
        ready=True,
        summary=summary,
        anomalies=anomalies,
        incidents=incidents,
        chart_available=CHART_PATH.exists(),
    )


@app.route("/chart.png")
def chart():
    if not CHART_PATH.exists():
        abort(404)
    return send_file(CHART_PATH, mimetype="image/png")


if __name__ == "__main__":
    app.run(debug=True)
