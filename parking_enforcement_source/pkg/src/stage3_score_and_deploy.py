"""
Stage 3 - Congestion Impact Score (per hotspot)
Stage 4 - Targeted Enforcement Engine (ranked zones + patrol windows)
All signals derived in-dataset. Fully explainable.
"""
import pandas as pd, numpy as np, json
g = pd.read_parquet('clustered.parquet')
grid = pd.read_parquet('grid_gi.parquet')

# map each point's grid cell Gi* z back onto points
gz = grid.set_index(['gx','gy'])['giz']
g['giz'] = g.set_index(['gx','gy']).index.map(gz).astype(float)

hot = g[g['cluster'] != -1].copy()
print(f"clustered violations: {len(hot):,} across {hot['cluster'].nunique()} hotspots")

def agg_hotspot(d):
    days = d['date'].nunique()
    vc = d['vehicle_type'].mode()
    # peak window: top 2 contiguous-ish hours
    hr = d['hour'].value_counts().sort_values(ascending=False)
    top_hours = sorted(hr.head(3).index.tolist())
    js = d['junction_name'].replace('No Junction', np.nan).dropna()
    label = js.mode().iat[0] if len(js) else f"{d['police_station'].mode().iat[0]} area"
    return pd.Series({
        'label': label,
        'station': d['police_station'].mode().iat[0],
        'lat': d['latitude'].mean(), 'lng': d['longitude'].mean(),
        'n': len(d),
        'days_active': days,
        'recurrence': len(d)/max(days,1),              # persistence
        'crit': d['crit_w'].mean(),
        'foot': d['veh_w'].mean(),
        'junction_frac': d['at_junction'].mean(),
        'peak_frac': d['is_peak'].mean(),
        'giz': d['giz'].max(),
        'top_vehicle': vc.iat[0] if len(vc) else 'NA',
        'peak_hours': top_hours,
    })

H = hot.groupby('cluster').apply(agg_hotspot).reset_index()

# ---- normalise components to 0-1 ----
def nrm(s):
    s = s.astype(float); 
    return (s - s.min())/(s.max()-s.min()+1e-9)
H['c_volume']     = nrm(np.log1p(H['n']))
H['c_recurrence'] = nrm(H['recurrence'])
H['c_crit']       = nrm(H['crit'])
H['c_foot']       = nrm(H['foot'])
H['c_junction']   = H['junction_frac']
H['c_peak']       = H['peak_frac']
H['c_sig']        = nrm(H['giz'])

# ---- Congestion Impact Score (transparent weights, sum=1) ----
# NOTE: temporal (c_peak) dropped — timestamps proven to be enforcement-LOGGING
# time, not violation time (constant seconds + impossible evening drop-off).
# Score rests only on trustworthy structural signals.
W = dict(c_volume=.24, c_sig=.20, c_junction=.16, c_crit=.15,
         c_recurrence=.15, c_foot=.10)
H['impact'] = sum(H[k]*w for k,w in W.items())
H['impact'] = (H['impact']/H['impact'].max()*100).round(1)
H['rank'] = H['impact'].rank(ascending=False, method='first').astype(int)
H = H.sort_values('rank')

# priority tier
H['tier'] = pd.cut(H['impact'], [0,40,60,80,100],
                   labels=['Monitor','Medium','High','Critical'])

print("\n================ TOP 15 ENFORCEMENT PRIORITIES ================")
for _,r in H.head(15).iterrows():
    wins = ','.join(f"{h:02d}:00" for h in r['peak_hours'])
    print(f"#{r['rank']:2d} [{r.tier:8s}] {r.impact:5.1f} | {r.label[:34]:34s} "
          f"| n={int(r.n):4d} | {r.top_vehicle[:11]:11s} | logged {wins}")

# enforcement blind-spot evidence (system-wide)
late = (g['hour']>=15).mean()*100
print(f"\nEnforcement blind-spot: only {late:.1f}% of tickets logged after 15:00 IST")
print("  -> evening parking violations are essentially un-logged (not absent).")

# ---------- Stage 4 : patrol deployment (SPATIAL beats, not time shifts) ----------
# Because the time signal is enforcement-logging (not violation time), we deploy
# by geography: group the highest-impact hotspots into station-level patrol beats.
top = H[H['impact'] >= 45].copy()
beats = (top.groupby('station')
            .agg(zones=('label','count'),
                 total_impact=('impact','sum'),
                 max_impact=('impact','max'),
                 top_zone=('label', lambda s: s.iloc[0]))
            .reset_index()
            .sort_values('total_impact', ascending=False))
print("\n============ PATROL BEATS (deploy by impact-density) ============")
for i,(_,r) in enumerate(beats.head(8).iterrows(),1):
    print(f"Beat {i}: {r.station:18s} | {int(r.zones)} hotspot(s) "
          f"| load {r.total_impact:5.1f} | lead: {r.top_zone[:30]}")

# save compact json for dashboard (well under 50MB)
out = H[['rank','label','station','lat','lng','n','days_active','recurrence',
         'crit','foot','junction_frac','peak_frac','giz','top_vehicle',
         'peak_hours','impact','tier',
         'c_volume','c_sig','c_junction','c_crit','c_recurrence','c_foot']].copy()
out = out.rename(columns={'peak_hours':'ticketing_window'})
out['ticketing_window'] = out['ticketing_window'].apply(list)
out['tier'] = out['tier'].astype(str)
out.to_json('hotspots.json', orient='records')
print(f"\nsaved -> hotspots.json ({len(out)} hotspots)")
