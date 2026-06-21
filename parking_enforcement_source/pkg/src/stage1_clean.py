"""
Gridlock Hackathon 2.0 - PS1 : Parking-Induced Congestion
Stage 1 - Cleaning & Feature Extraction (CSV-ONLY, no external data)
"""
import pandas as pd, numpy as np, re, json, warnings
warnings.filterwarnings('ignore')

print("Loading raw violations...")
df = pd.read_csv('data/violations.csv', low_memory=False)
print(f"  raw rows: {len(df):,}")

# ---- 1. Parse the violation_type list field into clean tags ----
def parse_types(v):
    if pd.isna(v): return []
    return re.findall(r'"([^"]+)"', str(v))
df['types'] = df['violation_type'].apply(parse_types)

PARKING_TERMS = ('PARKING', 'DOUBLE PARK')
def is_parking(types):
    return any(any(t.startswith(p) or p in t for p in PARKING_TERMS) for t in types)
df['is_parking'] = df['types'].apply(is_parking)

# ---- 2. Keep parking violations only ----
park = df[df['is_parking']].copy()
print(f"  parking-related rows: {len(park):,}")

# ---- 3. Keep credible records: approved validation (audit-safe) ----
#   (we keep 'approved' as the trusted core; report both counts)
approved = park[park['validation_status'] == 'approved'].copy()
print(f"  approved parking rows: {len(approved):,}")

# ---- 4. Geo sanity: clip to Bengaluru bounding box ----
BLR = dict(lat_min=12.7, lat_max=13.25, lng_min=77.35, lng_max=77.85)
g = approved[
    approved['latitude'].between(BLR['lat_min'], BLR['lat_max']) &
    approved['longitude'].between(BLR['lng_min'], BLR['lng_max'])
].copy()
print(f"  within Bengaluru bbox: {len(g):,}")

# ---- 5. Temporal features (IST) ----
g['ts'] = pd.to_datetime(g['created_datetime'], errors='coerce', utc=True).dt.tz_convert('Asia/Kolkata')
g = g.dropna(subset=['ts'])
g['hour'] = g['ts'].dt.hour
g['dow']  = g['ts'].dt.dayofweek          # 0=Mon
g['date'] = g['ts'].dt.date
# Bengaluru peak windows (morning 8-11, evening 17-21)
g['is_peak'] = g['hour'].between(8,10) | g['hour'].between(17,20)

# ---- 6. Road-criticality weight from the violation taxonomy ----
#   higher = more disruptive to flow (BTP's own categories)
CRIT = {
    'PARKING NEAR ROAD CROSSING': 1.0,
    'PARKING NEAR TRAFFIC LIGHT OR ZEBRA CROSS': 1.0,
    'PARKING IN A MAIN ROAD': 0.9,
    'DOUBLE PARKING': 0.85,
    'PARKING OPPOSITE TO ANOTHER PARKED VEHICLE': 0.8,
    'PARKING NEAR BUSTOP/SCHOOL/HOSPITAL ETC': 0.7,
    'PARKING ON FOOTPATH': 0.55,
    'WRONG PARKING': 0.5,
    'NO PARKING': 0.4,
    'PARKING OTHER THAN BUS STOP': 0.4,
}
def crit_weight(types):
    ws = [CRIT.get(t, 0.0) for t in types]
    return max(ws) if ws else 0.3
g['crit_w'] = g['types'].apply(crit_weight)

# ---- 7. Vehicle obstruction footprint ----
FOOT = {  # rough carriageway footprint multiplier
    'SCOOTER':0.3,'MOTOR CYCLE':0.3,'MOPED':0.3,
    'CAR':1.0,'PASSENGER AUTO':0.7,'GOODS AUTO':0.8,'MAXI-CAB':1.2,'VAN':1.2,
    'LGV':1.6,'PRIVATE BUS':2.2,'TANKER':2.0,'TEMPO':1.4,
}
g['veh_w'] = g['vehicle_type'].map(FOOT).fillna(1.0)

# ---- 8. Junction flag (chokepoint) ----
jn = g['junction_name'].fillna('No Junction')
g['at_junction'] = ~jn.isin(['No Junction','NULL'])

print("\n=== CLEANED CORE ===")
print(f"  final rows: {len(g):,}")
print(f"  date span : {g['ts'].min()}  ->  {g['ts'].max()}")
print(f"  at junction: {g['at_junction'].mean()*100:.1f}%")
print(f"  peak-hour  : {g['is_peak'].mean()*100:.1f}%")

keep = ['id','latitude','longitude','location','vehicle_type','veh_w',
        'types','crit_w','police_station','junction_name','at_junction',
        'ts','hour','dow','date','is_peak']
g[keep].to_parquet('clean_parking.parquet', index=False)
print("\nsaved -> clean_parking.parquet")
