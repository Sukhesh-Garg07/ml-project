"""Generate the demo dataset: data/demo/predictive_maintenance.csv.

A small synthetic manufacturing dataset (~600 rows) in the industrial
spirit of the AMLBID paper: sensor readings from a machine, with a
binary failure target. The failure rule is a simple, learnable
combination of temperature, vibration and pressure, plus noise -- so
different classifiers genuinely perform differently on it, which is
what a recommender demo needs. No download required.

Run: python scripts/generate_demo_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

N_ROWS = 600
SEED = 42


def main() -> None:
    rng = np.random.default_rng(SEED)
    temperature = rng.normal(72, 8, N_ROWS)          # deg C
    vibration = rng.normal(3.5, 1.2, N_ROWS)         # mm/s
    pressure = rng.normal(5.0, 0.8, N_ROWS)          # bar
    rpm = rng.normal(1800, 150, N_ROWS)
    humidity = rng.normal(45, 10, N_ROWS)            # %
    operating_hours = rng.uniform(0, 5000, N_ROWS)

    # Failure risk rises with hot + shaky + high-pressure operation.
    risk = (
        0.06 * (temperature - 72)
        + 0.9 * (vibration - 3.5)
        + 0.8 * (pressure - 5.0)
        + 0.0002 * operating_hours
        + rng.normal(0, 1.0, N_ROWS)
    )
    failure = (risk > 1.5).astype(int)

    df = pd.DataFrame(
        {
            "temperature": np.round(temperature, 2),
            "vibration": np.round(vibration, 2),
            "pressure": np.round(pressure, 2),
            "rpm": np.round(rpm, 1),
            "humidity": np.round(humidity, 2),
            "operating_hours": np.round(operating_hours, 1),
            "failure": failure,
        }
    )
    out = Path("data/demo/predictive_maintenance.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {out}: {len(df)} rows, failure rate {df['failure'].mean():.3f}")


if __name__ == "__main__":
    main()
