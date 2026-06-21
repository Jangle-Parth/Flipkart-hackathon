# Parking Enforcement Intelligence — Bengaluru

**Gridlock Hackathon 2.0 · Round 2 · Problem Statement 1 (Poor Visibility on Parking-Induced Congestion)**

An AI system that detects illegal-parking hotspots from Bengaluru Traffic Police violation
data, scores each hotspot by its real congestion impact, and turns the result into a
targeted enforcement plan — delivered as an interactive command console.

**Built 100% from the supplied dataset. No external data is used (per hackathon rules).**

---

## The key insight

Across all 298,450 records the timestamp's seconds value is identical, and ticket activity
collapses to ~1% after 3 PM. Illegal parking does not stop in the evening — so these
timestamps record **when patrols log tickets, not when violations occur**. A naive heatmap
of this data just re-draws today's patrol routes. Our Congestion Impact Score is engineered
to ignore that biased time signal and rank zones on trustworthy spatial structure instead.

---

## What it produces

- **319** density hotspots (DBSCAN) — **278** statistically significant at 99% (Getis-Ord Gi*)
- A transparent **Congestion Impact Score** per hotspot (6 in-dataset signals)
- A ranked enforcement priority queue + station-level patrol beats
- An interactive dashboard: impact-ranked map, priority queue, 24-hour enforcement clock

---

## How to run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place the dataset (download from the hackathon) at:
#    data/violations.csv

# 3. Run the full pipeline
python run_all.py

# 4. Open the result in any browser:
#    dashboard/parking_enforcement_dashboard.html
```

A pre-built dashboard is already included at
`dashboard/parking_enforcement_dashboard.html` — open it directly, no setup needed.

---

## Pipeline

| Stage | Script | Does |
|-------|--------|------|
| 1 | `src/stage1_clean.py` | Clean, filter to approved parking violations, feature engineering |
| 2 | `src/stage2_hotspots.py` | DBSCAN clusters + Getis-Ord Gi* significance |
| 3 | `src/stage3_score_and_deploy.py` | Congestion Impact Score + patrol beats |
| 4 | `src/build_dashboard.py` | Build data bundle, render the console |

## Congestion Impact Score

```
Impact = 0.24·Volume + 0.20·Significance + 0.16·Junction
       + 0.15·RoadCriticality + 0.15·Recurrence + 0.10·VehicleFootprint
```

Every input maps to a field BTP already records (count, Gi* z-score, `junction_name`,
`violation_type`, recurrence-per-day, `vehicle_type`) — so each score is defensible
line-by-line.

## Tech

Python · pandas · scikit-learn (DBSCAN) · SciPy (Getis-Ord Gi*) · Leaflet (map).

---

*Author: Parth Jangle*
