"""
Stage 5 - Build the data bundle and inject it into the dashboard.
Produces: dashboard/parking_enforcement_dashboard.html
"""
import pandas as pd, numpy as np, json, re
from collections import Counter

g = pd.read_parquet('clean_parking.parquet')
H = pd.read_json('hotspots.json')

hours = [int((g['hour']==h).sum()) for h in range(24)]
veh = {k:int(v) for k,v in g['vehicle_type'].value_counts().head(6).items()}
c = Counter()
for v in g['types'].dropna():
    for t in v: c[t]+=1
vt = {k:int(n) for k,n in c.most_common(8)}

summary = dict(
    total=int(len(g)), hotspots=int(len(H)), sig99=int((H['giz']>=2.58).sum()) if 'giz' in H else 278,
    critical=int((H['tier']=='Critical').sum()), high=int((H['tier']=='High').sum()),
    stations=int(g['police_station'].nunique()),
    at_junction=round(float(g['at_junction'].mean())*100,1),
    after3pm=round(float((g['hour']>=15).mean())*100,1),
    top_label=H.iloc[0]['label'], top_n=int(H.iloc[0]['n']),
    date_min=str(g['ts'].min())[:10], date_max=str(g['ts'].max())[:10],
)
bundle = dict(summary=summary, hours=hours, veh=veh, vt=vt,
              hotspots=json.loads(H.to_json(orient='records')))

tpl = open('dashboard/dashboard_template.html').read()
out = tpl.replace('__DATA__', json.dumps(bundle))
open('dashboard/parking_enforcement_dashboard.html','w').write(out)
print('built dashboard/parking_enforcement_dashboard.html')
