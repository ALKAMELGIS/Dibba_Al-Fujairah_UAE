"""Builds data/dibba.json (and the GeoJSON/CSV downloads) for the story, the map and the landing page.
Inputs are the analysis outputs of the paper (out2/, outR/); run after the analysis scripts."""
import json, math, os, sys, numpy as np, geopandas as gpd, pandas as pd
from shapely.geometry import Point, Polygon, box, mapping
from shapely.ops import unary_union
from shapely.geometry.polygon import orient
from shapely.geometry import MultiPolygon
def cw(g):  # d3 (spherical) wants clockwise exterior rings
    return MultiPolygon([orient(p, -1.0) for p in g.geoms]) if g.geom_type == 'MultiPolygon' else orient(g, -1.0) if g.geom_type == 'Polygon' else g
W = os.environ.get('WORK', '/home/claude/work'); ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f'{ROOT}/data'; os.makedirs(f'{OUT}/geojson', exist_ok=True); os.makedirs(f'{OUT}/csv', exist_ok=True)
R = json.load(open(f'{W}/out2/results.json')); RR = json.load(open(f'{W}/out2/risk_register.json'))
RG = json.load(open(f'{W}/outR/regional_z35.json')); DD = json.load(open(f'{W}/outR/dibba_dustfree.json'))
C3 = json.load(open(f'{W}/outR/case3.json')); PM = json.load(open(f'{W}/outR/permanent.json')); FU = json.load(open(f'{W}/outR/future.json'))
G = np.load(f'{W}/outR/regional_grids_z35.npz'); FN = np.load(f'{W}/outR/future.npz')
RX0, RY1, RR_ = 368000, 2872000, 60; NY, NX = G['dem'].shape
def at(a, x, y):
    r, c = int((RY1 - y) // RR_), int((x - RX0) // RR_)
    return float(a[min(max(r, 0), NY - 1), min(max(c, 0), NX - 1)])
r5 = lambda v: round(float(v), 5)
def ring(geom, tol=0):
    g = geom.simplify(tol) if tol else geom
    g = max(g.geoms, key=lambda p: p.area) if g.geom_type == 'MultiPolygon' else g
    g = orient(g, -1.0)
    return [[r5(x), r5(y)] for x, y in g.exterior.coords]
def geo(geom, tol):  # WGS84 geometry dict, simplified in metres first
    g = cw(gpd.GeoSeries([geom.simplify(tol)], crs=32640).to_crs(4326).iloc[0])
    return json.loads(json.dumps(mapping(g), default=float), parse_float=lambda s: round(float(s), 5))
cls = lambda v: 0 if v < .5 else 1 if v <= 50 else 2 if v <= 250 else 3 if v <= 1000 else 4

# study area (dissolved municipal boundary only — zone polygons are not published here)
Z = gpd.read_file('/home/claude/in/src/Dibba_Zone_Boundary.shp').to_crs(32640); study = unary_union(Z.geometry).buffer(0)
D = {'loc': geo(study, 40)}
# hexagons (400 m) with exposure, suitability, risk and dust reach
H = gpd.read_file(f'{W}/out2/hex2.gpkg')
H['rr'] = [at(G['popin'], p.x, p.y) for p in H.geometry.centroid]
import rasterio
from rasterio.features import rasterize as _rz
with rasterio.open(f'{W}/deliver2/Rasters/Suitability_S.tif') as _r: SS = _r.read(1); _T = _r.transform; _sh = SS.shape
with rasterio.open(f'{W}/deliver2/Rasters/Exclusion_S2.tif') as _r: EXC = _r.read(1)
_id = _rz([(g, i + 1) for i, g in enumerate(H.geometry)], out_shape=_sh, transform=_T, fill=0, dtype='int32')
_ok = (EXC == 0) & (SS > -1); _cnt = np.bincount(_id[_ok], minlength=len(H) + 1); _sum = np.bincount(_id[_ok], weights=SS[_ok], minlength=len(H) + 1)
_mx = np.zeros(len(H) + 1); np.maximum.at(_mx, _id[_ok], SS[_ok])
H['sf'] = np.where(_cnt[1:] > 0, _sum[1:] / np.maximum(_cnt[1:], 1), np.nan); H['smax'] = np.where(_cnt[1:] > 0, _mx[1:], np.nan)
br = R['suit_breaks']; H['sc2'] = [0 if np.isnan(v) else 1 + int(np.searchsorted(br, v, side='right')) for v in H['smax']]
Hw = H.to_crs(4326)
D['hex'] = [dict(g=ring(g), p=round(r['pop']), e=round(float(r.E), 1), ec=int(r.E_cls), s=round(float(r.S), 3), sc=int(r.sc2), k=int(r.risk_cat),
                 rr=round(r.rr), rc=cls(r.rr), f=round(float(r.feas_frac), 2), n=round(float(r.ndvi), 2), sl=round(float(r.slope), 1), z=r.zone.title())
            for g, (_, r) in zip(Hw.geometry, H.iterrows())]
# sites
S = R['sites']; ll = lambda x, y: [r5(v) for v in gpd.GeoSeries([Point(x, y)], crs=32640).to_crs(4326).iloc[0].coords[0]]
names = {'Existing': ['Ghob cement plant', 'مصنع إسمنت الغوب'], 'A1': ['A1 · Al Busseira', 'A1 · البصيرة'], 'A2': ['A2 · next to the plant', 'A2 · بجوار المصنع'], 'A3': ['A3 · Dhaher Al Safwa', 'A3 · ظاهر الصفوة']}
sites = []
for s in S:
    sites.append(dict(id=s['id'], kind='existing' if s['id'] == 'Existing' else 'alt', xy=[s['lon'], s['lat']], en=names[s['id']][0], ar=names[s['id']][1], S=round(s['S_disk'], 3),
                      pei=round(s['PEI']), peir=round(s.get('PEI_red_pct') or 0), p5=round(s['pop5km']), p3=round(s['pop3km']), slope=round(s['slope_mean'], 1), elev=round(s['elev_mean']),
                      patch=round(s['patch_km2'] or 0, 2), rr=round(C3['existing'] if s['id'] == 'Existing' else at(G['popin'], s['x'], s['y']))))
for q in DD['candidates']:
    sites.append(dict(id=q['id'], kind='dibba', xy=[q['lon'], q['lat']], en=f"{q['id']} · {q['zone'].title()}", ar=q['id'], S=round(q['S'], 3), rr=round(q['res_c']), rw=round(q['residents_reached_max']),
                      slope=round(q['slope'], 1), dist=round(q['dist_plant_km'], 1)))
em = lambda q: ['Ras Al Khaimah', 'رأس الخيمة'] if 'رأس' in q['emirate'] else ['Sharjah', 'الشارقة']
for q in RG['candidates']:
    sites.append(dict(id=q['id'], kind='regional', xy=[q['lon'], q['lat']], en=f"{q['id']} · {em(q)[0]}", ar=f"{q['id']} · {em(q)[1]}", S=round(q['S'], 3), rr=0, slope=round(q['slope'], 1),
                      elev=round(q['elev']), patch=round(q['patch_km2'], 1), dist=round(q['dist_from_plant_km']), rail=round(q['d_rail'], 1), road=round(q['d_road'], 1)))
sites.append(dict(id='P1', kind='perm', xy=[PM['lon'], PM['lat']], en='P1 · permanent site', ar='P1 · الموقع الدائم', S=round(PM['S'], 3), rr=0, slope=round(PM['slope']), elev=round(PM['elev']),
                  patch=round(PM['core_km2'], 1), dist=round(PM['dist_plant_km']), rail=round(PM['d_rail_km'], 1), road=round(PM['d_road_km'], 1), r7=round(PM['res_zone7'])))
D['sites'] = sites
# dust zones (3 km + 5 km downwind) as polygons
import sys as _s; _s.path.insert(0, f'{W}/scripts')
from rasterio.features import shapes
from rasterio.transform import from_origin
from shapely.geometry import shape
from scipy.spatial import cKDTree
from pyproj import Transformer
E5 = json.load(open(f'{W}/rawR/era5_grid.json')); keys = list(E5); tw = Transformer.from_crs(4326, 32640, always_xy=True)
ex, ey = tw.transform([float(k.split(',')[1]) for k in keys], [float(k.split(',')[0]) for k in keys]); KT = cKDTree(np.c_[ex, ey])
rcx = RX0 + RR_ * (np.arange(NX) + .5); rcy = RY1 - RR_ * (np.arange(NY) + .5); SECT = np.arange(16) * 22.5
def zone(x, y, ra=3, rd=5, fmin=.10):
    F = E5[keys[KT.query([x, y])[1]]]['F']; sub = (slice(max(0, int((RY1 - y - 6000) // RR_)), int((RY1 - y + 6000) // RR_)), slice(max(0, int((x - 6000 - RX0) // RR_)), int((x + 6000 - RX0) // RR_)))
    DX, DY = np.meshgrid(rcx[sub[1]] - x, rcy[sub[0]] - y); d = np.hypot(DX, DY) / 1000; to = (np.degrees(np.arctan2(DX, DY)) + 360) % 360; K = d <= ra
    for k, f in enumerate(F):
        if f >= fmin: K |= (np.abs(((to - (SECT[k] + 180) % 360) + 180) % 360 - 180) <= 22.5) & (d <= rd)
    T = from_origin(RX0 + sub[1].start * RR_, RY1 - sub[0].start * RR_, RR_, RR_)
    return unary_union([shape(s) for s, v in shapes(K.astype('uint8'), mask=K, transform=T)])
xy = {s['id']: (s['x'], s['y']) for s in S}; xy.update({q['id']: (q['x'], q['y']) for q in DD['candidates']}); xy['P1'] = (PM['x'], PM['y'])
D['zones'] = {k: geo(zone(*xy[k]), 60) for k in ['Existing', 'A1', 'A2', 'A3', 'D1', 'D2', 'D3', 'D4', 'D5', 'P1']}
# regional layer: 1 km hexagons over UAE land in the search window
win = box(RX0 + 6000, RY1 - NY * RR_ + 6000, RX0 + NX * RR_ - 6000, RY1 - 6000); s_ = 700.0; hw = math.sqrt(3) * s_
hx = []
for j, yy in enumerate(np.arange(win.bounds[1], win.bounds[3], 1.5 * s_)):
    for xx in np.arange(win.bounds[0] + (hw / 2 if j % 2 else 0), win.bounds[2], hw):
        if not (G['uae'][int((RY1 - yy) // RR_), int((xx - RX0) // RR_)] and not G['sea'][int((RY1 - yy) // RR_), int((xx - RX0) // RR_)]): continue
        poly = Polygon([(xx + s_ * math.cos(math.radians(60 * k + 30)), yy + s_ * math.sin(math.radians(60 * k + 30))) for k in range(6)])
        hx.append((poly, xx, yy))
RH = gpd.GeoDataFrame(geometry=[h[0] for h in hx], crs=32640)
RH['rr'] = [at(G['popin'], x, y) for _, x, y in hx]; RH['feas'] = [at(G['feas'].astype(float), x, y) for _, x, y in hx]
RH['set'] = [at(G['settle'].astype(float), x, y) for _, x, y in hx]; RH['perm'] = [at(FN['perm'].astype(float), x, y) for _, x, y in hx]
RHw = RH.to_crs(4326)
D['region'] = {'hex': [dict(g=ring(g), rc=cls(r.rr), f=int(r.feas > .5), st=int(r.set > .5), pm=int(r.perm > .5)) for g, (_, r) in zip(RHw.geometry, RH.iterrows())],
               'win': geo(win, 0)}
# wind, AHP, risk, cases
D['wind'] = dict(F=[round(v, 4) for v in R['wind']['F']], calm=round(R['wind']['calm'], 3), seasonal={k: [round(v, 4) for v in vv] for k, vv in R['wind']['seasonal'].items()},
                 spd=R['wind']['seasonal_spd'], mean=round(R['wind']['mean_spd'], 2))
grp = R['ahp']['groups']
D['ahp'] = dict(groups=[dict(n=n, w=round(w, 4)) for n, w in zip(grp['names'], grp['w'])], CR=round(grp['CR'], 4),
                crit=[dict(c=c, n=R['criteria'][c], g=g, i=round(R['ahp']['init'][c], 4), w=round(R['ahp']['final'][c], 4)) for g, cs in R['groups'].items() for c in cs])
D['risk'] = [dict(id=r['id'], en=r['risk'], sL=r['sq_L'], sI=r['sq_I'], s=r['sq_S'], rL=r['rl_L'], rI=r['rl_I'], r=r['rl_S']) for r in RR]
D['hexRisk'] = R['hex']['risk_matrix']
D['kpi'] = dict(p5=round(S[0]['pop5km']), pei=round(S[0]['PEI']), rrE=round(C3['existing']), rrA2=round(C3['A2']), shared=round(C3['shared_pct']), rrA1=round(C3['A1']),
                rrD1=round(DD['candidates'][0]['res_c']), study=round(R['study_km2']), feasS1=round(R['scen']['S1 Strict']['feasible_km2'], 1), feasS2=round(R['scen']['S2 Planning (mitigated)']['feasible_km2'], 1),
                dfDibba=round(DD['dustfree_land_km2']), dfDibbaB=round(DD['dustfree_feasible_km2'], 2), dfReg=round(RG['area']['zero_feasible_km2']), permKm2=round(PM['core_km2'], 1),
                growth=round(FU['tests_km2']['T3 grown +1 km, 3+5 km']), cr=round(grp['CR'], 4), W=round(R['wind']['F'][12] * 100, 1), ESE=round(R['wind']['F'][5] * 100, 1))
json.dump(D, open(f'{OUT}/dibba.json', 'w'), separators=(',', ':'), ensure_ascii=False)
print('dibba.json', round(os.path.getsize(f'{OUT}/dibba.json') / 1e6, 2), 'MB', len(D['hex']), 'hex', len(D['region']['hex']), 'regional hex')
# downloads
H.to_crs(4326).drop(columns=[c for c in H.columns if c.startswith('C') and c[1:].isdigit()]).to_file(f'{OUT}/geojson/Hex_Analysis_400m.geojson', driver='GeoJSON', COORDINATE_PRECISION=5)
pd.DataFrame(sites).drop(columns=['xy']).assign(lon=[s['xy'][0] for s in sites], lat=[s['xy'][1] for s in sites]).to_csv(f'{OUT}/csv/sites_all.csv', index=False)
gpd.GeoDataFrame(pd.DataFrame(sites).drop(columns=['xy']), geometry=[Point(*s['xy']) for s in sites], crs=4326).to_file(f'{OUT}/geojson/Sites_All.geojson', driver='GeoJSON')
gpd.GeoDataFrame({'site': list(D['zones'])}, geometry=[shape(v) for v in D['zones'].values()], crs=4326).to_file(f'{OUT}/geojson/Dust_Zones.geojson', driver='GeoJSON')
gpd.GeoDataFrame({'name': ['Dibba Al Fujairah study area']}, geometry=[shape(D['loc'])], crs=4326).to_file(f'{OUT}/geojson/Study_Area.geojson', driver='GeoJSON')
RHw.assign(res_in_dust_zone=RH.rr.round(), feasible=(RH.feas > .5).astype(int), permanent=(RH.perm > .5).astype(int)).drop(columns=['rr', 'feas', 'set', 'perm']).to_file(f'{OUT}/geojson/Regional_Hex_1km.geojson', driver='GeoJSON', COORDINATE_PRECISION=5)
pd.DataFrame(D['ahp']['crit']).rename(columns={'c': 'code', 'n': 'criterion', 'g': 'group', 'i': 'initial_weight', 'w': 'ahp_weight'}).to_csv(f'{OUT}/csv/ahp_weights.csv', index=False)
pd.DataFrame(RR).to_csv(f'{OUT}/csv/risk_register.csv', index=False)
pd.DataFrame({'sector_from_deg': np.arange(16) * 22.5, 'annual': R['wind']['F'], **{k: v for k, v in R['wind']['seasonal'].items()}}).to_csv(f'{OUT}/csv/era5_wind_rose.csv', index=False)
pd.DataFrame([dict(site=s['id'], S=s['S_disk'], patch_km2=s['patch_km2'], pop3km=s['pop3km'], pop5km=s['pop5km'], pop10km=s['pop10km'], PEI=s['PEI'], PEI_reduction_pct=s.get('PEI_red_pct'),
               slope=s['slope_mean'], elev=s['elev_mean'], d_settle_km=s['d_settle'], d_road_km=s['d_road'], d_limestone_km=s['d_limestone'], BII=s['BII'], BII_belt=s['BII_belt']) for s in S]).to_csv(f'{OUT}/csv/sites_comparison.csv', index=False)
print('downloads written')
