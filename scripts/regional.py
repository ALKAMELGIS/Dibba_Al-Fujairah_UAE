import os
"""Regional zero-exposure search for cement-plant relocation sites (UAE land within ~50 km of the Ghob plant).
Rule Z1: no settlement / school / hospital within 3 km of the site in any direction, nor within 10 km in any wind
sector that blows >= 5 % of the time (ERA5 2015-2024 rose of the nearest 0.25° grid point)."""
import json, math, os, numpy as np, pandas as pd, geopandas as gpd, rasterio, duckdb
from rasterio.warp import reproject, Resampling
from rasterio.merge import merge
from rasterio.features import rasterize
from scipy import ndimage
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree
from skimage.measure import label
from shapely import wkb
from shapely.geometry import Point
from pyproj import Transformer
W = '/home/claude/work'; RAW = f'{W}/raw'; RR = f'{W}/rawR'; O = f'{W}/outR'; os.makedirs(O, exist_ok=True)
X0, X1, Y0, Y1, RES = 368000, 448000, 2770000, 2872000, 60
NX, NY = (X1 - X0) // RES, (Y1 - Y0) // RES; T = rasterio.transform.from_origin(X0, Y1, RES, RES); CRS = 'EPSG:32640'
xs = X0 + RES * (np.arange(NX) + .5); ys = Y1 - RES * (np.arange(NY) + .5); XX, YY = np.meshgrid(xs, ys)
tw = Transformer.from_crs(4326, 32640, always_xy=True); ti = Transformer.from_crs(32640, 4326, always_xy=True)
def km(m): return ndimage.distance_transform_edt(~m) * RES / 1000
def lin(x, a, b): return np.clip((x - a) / (b - a), 0, 1)
def ras(geoms, allt=True):
    g = [x for x in geoms if x is not None and not x.is_empty]
    return rasterize([(x, 1) for x in g], out_shape=(NY, NX), transform=T, fill=0, dtype='uint8', all_touched=allt).astype(bool) if g else np.zeros((NY, NX), bool)
def ov(name, where='1=1'):
    c = duckdb.connect(); df = c.execute(f"select * exclude(geometry), geometry from '{RR}/ov_{name}.parquet' where {where}").df()
    return gpd.GeoDataFrame(df.drop(columns='geometry'), geometry=[wkb.loads(bytes(b)) for b in df.geometry], crs=4326).to_crs(CRS)
def warp(src_arr, src_tr, src_crs, rs=Resampling.bilinear, dtype='float32'):
    out = np.zeros((NY, NX), dtype); reproject(src_arr, out, src_transform=src_tr, src_crs=src_crs, dst_transform=T, dst_crs=CRS, resampling=rs); return out
R = {}
# ---------- terrain
srcs = [rasterio.open(f) for f in [f'{RAW}/dem_N25E055.tif', f'{RAW}/dem_N25E056.tif', f'{RR}/dem_N24E055.tif', f'{RR}/dem_N24E056.tif']]
mos, tr = merge(srcs, bounds=(55.55, 24.95, 56.6, 26.05)); dem = warp(mos[0], tr, 'EPSG:4326'); dem[dem < -50] = 0
gy, gx = np.gradient(dem, RES); slope = np.hypot(gx, gy) * 100
pad = np.pad(dem, 1, mode='edge'); tri = np.zeros_like(dem)
for dy in (-1, 0, 1):
    for dx in (-1, 0, 1):
        if dx or dy: tri += (pad[1 + dy:1 + dy + NY, 1 + dx:1 + dx + NX] - dem) ** 2
tri = np.sqrt(tri)
np.in1d = np.isin
import pyproj
from pysheds.grid import Grid
from pysheds.sview import Raster, ViewFinder
vf = ViewFinder(affine=T, shape=dem.shape, crs=pyproj.Proj('EPSG:32640'), nodata=np.float32(-9999))
grid = Grid(viewfinder=vf); r = Raster(dem.astype('float64'), viewfinder=vf)
fl = grid.resolve_flats(grid.fill_depressions(grid.fill_pits(r))); fdir = grid.flowdir(fl); acc = np.array(grid.accumulation(fdir)) * RES * RES / 1e6
hand = np.array(grid.compute_hand(fdir, fl, Raster((acc >= 1).astype('float32'), viewfinder=vf)), dtype='float32'); hand[~np.isfinite(hand)] = 99
wadi10 = acc >= 10; d_w10 = km(wadi10)
# ---------- land cover, population
with rasterio.open('/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N24E054_Map.tif') as s:
    w = rasterio.windows.from_bounds(55.55, 24.95, 56.6, 26.05, s.transform); wc = warp(s.read(1, window=w), s.window_transform(w), s.crs, Resampling.mode, 'uint8')
sea = (wc == 80) & (dem <= 2)
pop = np.zeros((NY, NX), 'float32')
for f in ['worldpop_are_2020.tif', 'worldpop_omn_2020.tif']:
    with rasterio.open(f'{RAW}/{f}') as s:
        w = rasterio.windows.from_bounds(55.55, 24.95, 56.6, 26.05, s.transform); d = np.where(s.read(1, window=w) < 0, 0, s.read(1, window=w)).astype('float32')
        o = np.zeros((NY, NX), 'float32'); reproject(d, o, src_transform=s.window_transform(w), src_crs=s.crs, dst_transform=T, dst_crs=CRS, resampling=Resampling.sum); pop += np.nan_to_num(o)
# ---------- vectors
lu = ov('land_use'); b = ov('buildings'); pl = ov('places'); seg = ov('segments'); inf = ov('infrastructure')
dv = ov('division_area'); ctry = dv[(dv.subtype == 'country') & (dv['class'] == 'land')]; reg = dv[(dv.subtype == 'region') & (dv['class'] == 'land')]
uae = ras(ctry[ctry.country == 'AE'].geometry, False); oman = ras(ctry[ctry.country == 'OM'].geometry, False)
agri = ras(lu[lu.subtype.isin(['agriculture', 'horticulture'])].geometry) | (wc == 40)
mil = ras(lu[lu.subtype == 'military'].geometry); cem = ras(lu[lu.subtype == 'cemetery'].geometry); quarry = ras(lu[lu['class'] == 'quarry'].geometry)
indus = ras(lu[lu['class'] == 'industrial'].geometry); resl = ras(lu[lu.subtype == 'residential'].geometry)
air = ras([g.buffer(60) for g in inf[inf['class'].isin(['helipad', 'airport', 'aerodrome'])].geometry]) | ras(lu[lu.subtype.isin(['airport', 'aeroway'])].geometry) if 'subtype' in lu else 0
bc = b.geometry.centroid; cnt = np.zeros((NY, NX), 'float32')
c_ = ((bc.x - X0) // RES).astype(int); r_ = ((Y1 - bc.y) // RES).astype(int); ok = (c_ >= 0) & (c_ < NX) & (r_ >= 0) & (r_ < NY); np.add.at(cnt, (r_[ok], c_[ok]), 1)
yy, xx = np.mgrid[-4:5, -4:5]; disk = (np.hypot(xx, yy) * RES <= 250).astype('float32'); dens = ndimage.convolve(cnt, disk, mode='constant')
bnear = ndimage.binary_dilation(cnt > 0, iterations=2)
settle = ((wc == 50) & bnear) | resl | (dens >= 8) | (ndimage.uniform_filter(pop, 3) >= 2.2)
settle = ndimage.binary_closing(settle, iterations=1); lab = label(settle); a_ = np.bincount(lab.ravel()); settle &= (a_[lab] >= 6)  # >= 2.16 ha
schools = list(lu[lu['class'].isin(['school', 'kindergarten']) | (lu.subtype == 'education')].geometry.centroid) + list(pl[pl.cat.isin(['place_of_learning', 'college_university', 'elementary_school', 'high_school', 'school']) | pl.tax.fillna('').str.contains('school|kindergarten')].geometry)
health = list(lu[lu.subtype == 'medical'].geometry.centroid) + list(pl[pl.cat.isin(['hospital', 'outpatient_care_facility'])].geometry)
recep = ras([g.buffer(60) for g in schools + health])
major = seg[seg['class'].isin(['motorway', 'trunk', 'primary', 'secondary'])]; road = ras(major.geometry); rail = ras(seg[seg.subtype == 'rail'].geometry)
power = ras([g.buffer(30) for g in inf[(inf.subtype == 'power') & inf['class'].isin(['power_line', 'power_tower', 'substation', 'plant', 'minor_line'])].geometry])
water = ras([g.buffer(40) for g in inf[inf['class'].isin(['water_tower', 'storage_tank', 'drinking_water', 'pipeline', 'dam'])].geometry])
Zd = gpd.read_file('/home/claude/in/src/Dibba_Zone_Boundary.shp').to_crs(CRS); prot = ras(Zd[Zd.NameEn == 'AL WURAIAH'].geometry, False)
dibba = ras(Zd.geometry, False)
# ---------- geology (Macrostrat)
Gp = json.load(open(f'{RR}/geology_pts.json')); gx_, gy_ = tw.transform([p['lon'] for p in Gp], [p['lat'] for p in Gp])
code = {'sedimentary rocks': 1, 'intrusive igneous rocks': 2}
gc = np.array([code.get(p['units'][0][2], 3) if p['units'] else 0 for p in Gp]); _, ii = cKDTree(np.c_[gx_, gy_]).query(np.c_[XX.ravel(), YY.ravel()]); geo = gc[ii].reshape(NY, NX)
geo = np.where((geo == 0) & ~sea, 3, geo)
R['geology_units'] = sorted({(p['units'][0][0] if p['units'] else '') for p in Gp})
# ---------- ERA5 roses (nearest grid point per cell)
E5 = json.load(open(f'{RR}/era5_grid.json')); keys = list(E5)
ex_, ey_ = tw.transform([float(k.split(',')[1]) for k in keys], [float(k.split(',')[0]) for k in keys])
_, near = cKDTree(np.c_[ex_, ey_]).query(np.c_[XX.ravel(), YY.ravel()]); near = near.reshape(NY, NX)
SECT = np.arange(16) * 22.5
def kern(F, calm, rmax=10, L=2.5, res=RES):
    n = int(rmax * 1000 / res); a = np.arange(-n, n + 1) * res; DX, DY = np.meshgrid(a, -a); d = np.hypot(DX, DY) / 1000
    frm = ((np.degrees(np.arctan2(DX, DY)) + 360) % 360 + 180) % 360; ang = np.zeros_like(d); Fn = np.array(F) / np.sum(F)
    for k in range(16): dd = np.abs(((frm - SECT[k]) + 180) % 360 - 180); ang += np.exp(-.5 * (dd / 22.5) ** 2) * Fn[k]
    e = ((1 - calm) * ang / (22.5 * math.sqrt(2 * math.pi) / 22.5) + calm / 16) * np.exp(-d / L); e[d > rmax] = 0; return e
RA,RD,FMIN=float(os.environ.get('RA',3)),float(os.environ.get('RD',10)),float(os.environ.get('FMIN',.05)); SUF=os.environ.get('SUF','')
def footprint(F, ra=RA, rd=RD, fmin=FMIN, res=RES):
    n = int(rd * 1000 / res); a = np.arange(-n, n + 1) * res; DX, DY = np.meshgrid(a, -a); d = np.hypot(DX, DY) / 1000
    to = (np.degrees(np.arctan2(DX, DY)) + 360) % 360; K = d <= ra
    for k, f in enumerate(F):
        if f >= fmin: tk = (SECT[k] + 180) % 360; dd = np.abs(((to - tk) + 180) % 360 - 180); K |= (dd <= 22.5) & (d <= rd)
    return K.astype('float32')
recv = (settle | ndimage.binary_dilation(recep, iterations=1)).astype('float32')
hits = np.zeros((NY, NX), 'float32'); PEI = np.zeros((NY, NX), 'float32'); popin = np.zeros((NY, NX), 'float32')
# coarse 120 m for FFT speed
def co(a): return a[:NY // 2 * 2, :NX // 2 * 2].reshape(NY // 2, 2, NX // 2, 2).sum((1, 3))
def up(a): o = np.repeat(np.repeat(a, 2, 0), 2, 1); return np.pad(o, ((0, NY - o.shape[0]), (0, NX - o.shape[1])), mode='edge')
recv2 = co(recv); pop2 = co(pop)
for i, k in enumerate(keys):
    m = near == i
    if not m.any(): continue
    F = E5[k]['F']; K = footprint(F, res=120); h = up(fftconvolve(recv2, K[::-1, ::-1], mode='same')); hits[m] = h[m]
    pi = up(fftconvolve(pop2, K[::-1, ::-1], mode='same')); popin[m] = pi[m]
    Ke = kern(F, E5[k]['calm'], res=120); pe = up(fftconvolve(pop2, Ke[::-1, ::-1], mode='same')); PEI[m] = pe[m]
zero = hits < 0.5
# ---------- exclusion (planning scenario S2 + zero exposure)
dset = km(settle); drec = km(recep)
EX = {'Outside UAE (Oman) / sea': ~uae | sea | (wc == 80), 'Settlements + 0.5 km': dset <= .5, 'Schools & hospitals + 1 km': drec <= 1,
      'Wadi Wurayah zone + 500 m': km(prot) <= .5, 'Flood zones': ((hand <= 3) & (d_w10 <= .3)) | (d_w10 <= .1),
      'Military, cemetery, airport + 500 m; Oman border 1 km': (km(mil | cem | (air if isinstance(air, np.ndarray) else np.zeros_like(mil))) <= .5) | (km(oman) <= 1),
      'Farms & tree cover': agri | (wc == 10), 'Slope > 30 %': slope > 30, 'Within 6 km of search-window edge': np.pad(np.zeros((NY-200,NX-200),bool),100,constant_values=True)}
excl = np.zeros((NY, NX), bool); R['excl_km2'] = {}
for k, m in EX.items(): R['excl_km2'][k] = float(m.sum() * RES * RES / 1e6); excl |= m
feas = ~excl; zf = feas & zero
R['dibba_zero_excl_km2'] = {k: float((m & zero & dibba).sum() * RES * RES / 1e6) for k, m in EX.items()}
R['rule']=dict(all_round_km=RA,downwind_km=RD,sector_min_freq=FMIN); R['area'] = dict(region_km2=float(NY * NX * RES * RES / 1e6), uae_land_km2=float((uae & ~sea).sum() * RES * RES / 1e6), feasible_km2=float(feas.sum() * RES * RES / 1e6),
                 zero_km2=float((zero & uae & ~sea).sum() * RES * RES / 1e6), zero_feasible_km2=float(zf.sum() * RES * RES / 1e6))
# ---------- criteria (same definitions as the Dibba model; vegetation from WorldCover regionally)
P5k = up(fftconvolve(pop2, (np.hypot(*np.meshgrid(np.arange(-42, 43), np.arange(-42, 43))) * 120 <= 5000).astype('float32'), mode='same'))
vegf = ndimage.uniform_filter(((wc == 10) | (wc == 20) | (wc == 40)).astype('float32'), 21)
C = {'C1': lin(dset, 1, 6), 'C2': 1 - lin(P5k, 0, np.percentile(P5k[uae], 95)), 'C3': lin(drec, 2, 8), 'C4': 1 - lin(PEI, np.percentile(PEI[uae], 5), np.percentile(PEI[uae], 95)),
     'C5': 1 - lin(vegf, .02, .3), 'C6': lin(ndimage.uniform_filter(((wc == 10) | (wc == 40)).astype('float32'), 51), 0, .1),
     'C7': np.select([wc == 60, wc == 20, wc == 30, wc == 10, wc == 40, wc == 50, wc == 80], [1, .75, .7, .2, .1, 0, 0], .5), 'C8': np.minimum(lin(d_w10, .2, 1.5), lin(hand, 2, 15)),
     'C9': 1 - (1 - lin(hand, 2, 20)) * (1 - lin(slope, 5, 20)), 'C10': 1 - lin(np.minimum(km(geo == 1), km(quarry)), 0, 12), 'C11': np.select([geo == 1, geo == 3, geo == 2], [1, .7, .5], .5),
     'C12': 1 - lin(km(road), .3, 6), 'C13': 1 - lin(km(power), .3, 6), 'C14': 1 - lin(km(rail), 5, 40), 'C15': 1 - lin(km(water), .5, 8),
     'C16': 1 - lin(slope, 2, 15), 'C17': 1 - lin(dem, 30, 500), 'C18': 1 - lin(tri, 2, 15)}
C['C7'] = np.where(indus | quarry, 1.0, np.where(agri, .1, C['C7']))
WF = json.load(open(f'{W}/out2/results.json'))['ahp']['final']; keys_c = list(WF)
S = sum(WF[k] * C[k] for k in keys_c).astype('float32')
# ---------- sites: zero-exposure feasible patches >= 1.2 km2, half-width >= 200 m, spacing >= 5 km
AREQ = 1.2; lab = label(zf, connectivity=2); ar = np.bincount(lab.ravel()) * RES * RES / 1e6; ar[0] = 0
edt = ndimage.distance_transform_edt(zf) * RES; Sf = ndimage.uniform_filter(np.where(zf, S, 0), 11)
cands = []
for i in np.argsort(-ar):
    if ar[i] < AREQ or i == 0: break
    m = (lab == i) & (edt >= 200)
    if not m.any(): continue
    work = np.where(m, Sf, -1)
    for _ in range(3):
        k = int(np.argmax(work)); r0, c0 = divmod(k, NX)
        if work[r0, c0] < 0: break
        if all(math.hypot(xs[c0] - q['x'], ys[r0] - q['y']) >= 5000 for q in cands): cands.append(dict(x=float(xs[c0]), y=float(ys[r0]), r=r0, c=c0, patch=int(i), patch_km2=float(ar[i])))
        work[max(0, r0 - 85):r0 + 86, max(0, c0 - 85):c0 + 86] = -1
        if ar[i] < 3 * AREQ: break
NFP = int(AREQ * 1e6 / RES ** 2)
for q in cands:
    rr_, cc_ = np.nonzero(lab == q['patch']); o = np.argsort(np.hypot(rr_ - q['r'], cc_ - q['c']))[:NFP]; fm = np.zeros((NY, NX), bool); fm[rr_[o], cc_[o]] = True
    mean = lambda a: float(np.nanmean(a[fm]))
    q['S'] = mean(S); q['crit'] = {k: mean(C[k]) for k in keys_c}
    q['lon'], q['lat'] = [round(v, 5) for v in ti.transform(q['x'], q['y'])]
    q.update(slope=mean(slope), tri=mean(tri), elev=mean(dem), d_settle=float(dset[q['r'], q['c']]), d_recep=float(drec[q['r'], q['c']]), d_road=float(km(road)[q['r'], q['c']]),
             d_rail=float(km(rail)[q['r'], q['c']]), d_power=float(km(power)[q['r'], q['c']]), d_limestone=float(min(km(geo == 1)[q['r'], q['c']], km(quarry)[q['r'], q['c']])),
             d_quarry=float(km(quarry)[q['r'], q['c']]), d_wadi10=float(d_w10[q['r'], q['c']]), hand=float(hand[q['r'], q['c']]), geo=int(geo[q['r'], q['c']]),
             PEI=float(PEI[q['r'], q['c']]), pop_in_dust_zone=float(popin[q['r'], q['c']]), recv_in_dust_zone=float(hits[q['r'], q['c']]),
             pop5=float(pop[np.hypot(XX - q['x'], YY - q['y']) <= 5000].sum()), pop10=float(pop[np.hypot(XX - q['x'], YY - q['y']) <= 10000].sum()),
             era5=keys[int(near[q['r'], q['c']])], rose_top=[float(SECT[j]) for j in np.argsort(-np.array(E5[keys[int(near[q['r'], q['c']])]]['F']))[:3]])
    pt = Point(q['x'], q['y']); rg = reg[reg.contains(pt)]; q['emirate'] = rg.name.iloc[0] if len(rg) else '—'
    q['footprint'] = fm
cands = sorted(cands, key=lambda q: -q['S'])[:5]
for i, q in enumerate(cands, 1): q['id'] = f'R{i}'
# Ghob plant, A1, A3 under the same zero-exposure test
D = json.load(open(f'{W}/out2/results.json'))
ref = []
for s in D['sites']:
    r0, c0 = int((Y1 - s['y']) // RES), int((s['x'] - X0) // RES)
    ref.append(dict(id=s['id'], recv_in_dust_zone=float(hits[r0, c0]), pop_in_dust_zone=float(popin[r0, c0]), PEI=float(PEI[r0, c0]), d_settle=float(dset[r0, c0])))
plant = D['sites'][0]
for q in cands: q['dist_from_plant_km'] = math.hypot(q['x'] - plant['x'], q['y'] - plant['y']) / 1000
R['candidates'] = [{k: v for k, v in q.items() if k != 'footprint'} for q in cands]; R['reference'] = ref
R['emirate_names'] = {q['id']: q['emirate'] for q in cands}
R['excl_names']=list(EX); json.dump(R, open(f'{O}/regional{SUF}.json', 'w'), indent=1, default=float)
np.savez_compressed(f'{O}/regional_grids{SUF}.npz', dem=dem, S=S, zero=zero, feas=feas, excl=excl, settle=settle, recep=recep, uae=uae, oman=oman, sea=sea, hits=hits, PEI=PEI, road=road, rail=rail, popin=popin, slope=slope.astype('float32'), dset=dset.astype('float32'), drec=drec.astype('float32'), tri=tri.astype('float32'), water=water, power=power, quarry=quarry, geo=geo.astype('uint8'), prot=prot,
                    dibba=dibba, hand=hand, exbits=sum((m.astype('uint16')<<i) for i,m in enumerate(EX.values())).astype('uint16'), pop=pop, wc=wc, **{f'C_{k}':C[k].astype('float32') for k in keys_c}, **{f"FP_{q['id']}": q['footprint'] for q in cands})
print(json.dumps(R['area'], indent=0)); print(R['excl_km2'])
for q in R['candidates']: print(q['id'], q['emirate'], q['lon'], q['lat'], round(q['S'], 3), round(q['patch_km2'], 2), 'slope', round(q['slope'], 1), 'elev', round(q['elev']), 'dset', round(q['d_settle'], 2), 'road', round(q['d_road'], 2), 'rail', round(q['d_rail'], 1), 'lime', round(q['d_limestone'], 1), 'quarry', round(q['d_quarry'], 1), 'PEI', round(q['PEI'], 2), 'popzone', round(q['pop_in_dust_zone']), 'dist', round(q['dist_from_plant_km'], 1), q['rose_top'])
print(ref)
