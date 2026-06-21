"""
Stage 2 - Hotspot Detection
  (a) DBSCAN spatial clusters (density hotspots)
  (b) Getis-Ord Gi* on a ~150m grid (statistically significant hotspots, z-scores)
CSV-ONLY. No external data.
"""
import pandas as pd, numpy as np, warnings
from sklearn.cluster import DBSCAN
from scipy.spatial import cKDTree
warnings.filterwarnings('ignore')

g = pd.read_parquet('clean_parking.parquet')
print(f"points: {len(g):,}")

# ---------- (a) DBSCAN density clusters (haversine) ----------
coords = np.radians(g[['latitude','longitude']].values)
eps_m = 60                      # 60 m neighbourhood
eps = eps_m / 6371000.0
db = DBSCAN(eps=eps, min_samples=25, metric='haversine', algorithm='ball_tree', n_jobs=-1)
g['cluster'] = db.fit_predict(coords)
n_clusters = g['cluster'].nunique() - (1 if -1 in g['cluster'].values else 0)
print(f"DBSCAN: {n_clusters} dense clusters | noise pts: {(g['cluster']==-1).sum():,}")

# ---------- (b) Getis-Ord Gi* on a 150 m grid ----------
CELL_M = 150
mlat = 111_320.0
mlng = 111_320.0 * np.cos(np.radians(g['latitude'].mean()))
g['gx'] = ((g['longitude'] - g['longitude'].min()) * mlng // CELL_M).astype(int)
g['gy'] = ((g['latitude']  - g['latitude'].min())  * mlat // CELL_M).astype(int)

# weighted count per cell = each violation weighted by criticality x vehicle footprint
g['w'] = g['crit_w'] * g['veh_w'] * (1.3*g['is_peak'] + 1.0)
cell = (g.groupby(['gx','gy'])
          .agg(n=('id','size'), wsum=('w','sum'),
               lat=('latitude','mean'), lng=('longitude','mean'))
          .reset_index())
print(f"occupied 150m cells: {len(cell):,}")

# Gi* with a distance-band (350 m) neighbour set, includes self
xy = np.c_[cell['gx'], cell['gy']].astype(float)
tree = cKDTree(xy)
band = 350 / CELL_M
x = cell['wsum'].values
n = len(x)
Xbar = x.mean(); S = x.std()
gi_z = np.zeros(n)
pairs = tree.query_ball_point(xy, r=band)
for i, nbrs in enumerate(pairs):
    nbrs = np.array(nbrs)
    wi = len(nbrs)
    num = x[nbrs].sum() - Xbar*wi
    den = S*np.sqrt((n*wi - wi**2)/(n-1))
    gi_z[i] = num/den if den>0 else 0
cell['giz'] = gi_z
cell['hot'] = pd.cut(cell['giz'], [-np.inf,1.65,1.96,2.58,np.inf],
                     labels=['not-sig','90%','95%','99%'])

sig = cell[cell['giz']>=1.96].sort_values('giz', ascending=False)
print(f"\nGi* significant cells (>=95%): {len(sig):,}")
print(f"  99% confidence (z>=2.58): {(cell['giz']>=2.58).sum():,}")
print("\nTOP 10 statistically-significant parking hotspot cells:")
for _,r in sig.head(10).iterrows():
    near = g[(g.gx==r.gx)&(g.gy==r.gy)]
    js = near['junction_name'].replace('No Junction',np.nan).dropna()
    label = js.mode().iat[0] if len(js) else near['police_station'].mode().iat[0]
    print(f"  z={r.giz:5.1f} | n={int(r.n):4d} | {label[:48]}")

g.to_parquet('clustered.parquet', index=False)
cell.to_parquet('grid_gi.parquet', index=False)
print("\nsaved -> clustered.parquet, grid_gi.parquet")
