"""Join the nominal parameters by individual on-vine fruit ID for the paper record."""

import csv
import json
import os
from pathlib import Path
import numpy as np

D = Path(__file__).resolve().parent
C = Path(os.environ.get("LINKBOT_CROP", "/home/descfly/linkagent/physics"))
OUT = D / "results/finite"


def run():
    organs = json.loads((C / "build/canopy_organs.json").read_text())
    values = json.loads((C / "build/canopy_physics_values.json").read_text())
    with (C / "results/hand_contact/fruit_contacts.csv").open() as stream:
        sources = {
            r["fruit_id"]: r for r in csv.DictReader(stream) if r["plant"] != "Station"
        }
    items = []
    for key, r in organs.items():
        if r["kind"] != "Fruit":
            continue
        x = sources[r["id"]]
        assert x["plant"] == r["plant"] and x["maturity"] == r["maturity"]
        items.append(dict(x, physics_body=key, mass_kg=values[key]["mass_kg"]))
    assert len(sources) == len(items) == len({r["fruit_id"] for r in items})
    with (OUT / "fruit_individuals.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)
    cols = [
        "mass_kg",
        "plate_2p45N_N_mm",
        "plate_20N_N_mm",
        "DragonSkin30_static",
        "SmoothRubber_static",
    ]
    summary = {}
    for stage in [
        "Immature",
        "Mature green",
        "Breaker",
        "Turning",
        "Pink",
        "Red",
        "Deep red",
    ]:
        sample = [r for r in items if r["maturity"] == stage]
        summary[stage] = {"n": len(sample)}
        for col in cols:
            arr = np.array([float(r[col]) for r in sample])
            summary[stage][col] = dict(
                zip(
                    ("min", "p05", "median", "p95", "max"),
                    map(float, np.quantile(arr, [0, 0.05, 0.5, 0.95, 1.0])),
                )
            )
    data = dict(
        plants=len({r["plant"] for r in items}), fruits=len(items), maturity=summary
    )
    (OUT / "fruit_population.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    run()
