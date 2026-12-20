"""Build the raster overlays (PNG, Web Mercator) and vector layers (GeoJSON) used by the interactive map.

Input : the study geodatabase and GeoTIFF rasters (UTM 40N, 30 m) delivered with the paper.
Output: data/layers/*.png, data/layers/*.geojson and data/layers/layers.json (catalogue with legends).
Municipal zone boundaries are deliberately not exported.
"""
import json, os, numpy as np, pyogrio, rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling, transform_bounds
from rasterio.features import geometry_mask
from shapely.geometry import mapping
from PIL import Image
import matplotlib as mpl

SRC = '/home/claude/work/deliver3'; GDB = f'{SRC}/Dibba_CementRelocation.gdb'; RD = f'{SRC}/Rasters'
OUT = os.path.join(os.path.dirname(__file__), '..', 'data', 'layers'); os.makedirs(OUT, exist_ok=True)
study = pyogrio.read_dataframe(GDB, layer='StudyArea')
CAT = dict(rasters=[], vectors=[])

def hexs(c): return mpl.colors.to_hex(c)
def ramp(name, n=6):
    cm = mpl.colormaps[name] if isinstance(name, str) else name
    return cm, [hexs(cm(i / (n - 1))) for i in range(n)]
SUITCM = mpl.colors.LinearSegmentedColormap.from_list('suit', ['#e0301e', '#f39021', '#f6c500', '#8cc43f', '#2e9d3a'])
EXPCM = mpl.colors.LinearSegmentedColormap.from_list('exp', ['#2e9d3a', '#8cc43f', '#f6c500', '#f39021', '#e0301e'])
VEGCM = mpl.colors.LinearSegmentedColormap.from_list('veg', ['#c8a97e', '#e8dcb0', '#b7d77a', '#5aa83c', '#1c6b2a'])
DEMCM = mpl.colors.LinearSegmentedColormap.from_list('dem', ['#5f9e6e', '#c9d18c', '#e6c98a', '#b98c5a', '#8a6a4f', '#f2efe9'])

def warp(path, step=2):
    with rasterio.open(path) as r:
        a = r.read(1).astype('float64'); nd = r.nodata
        valid = np.isfinite(a) & ((a != nd) if nd is not None else True)
        inside = ~geometry_mask([mapping(g) for g in study.to_crs(r.crs).geometry], out_shape=a.shape, transform=r.transform)
        a[~(valid & inside)] = np.nan
        T, W, H = calculate_default_transform(r.crs, 'EPSG:3857', r.width, r.height, *r.bounds, resolution=30 * step)
        b = np.full((H, W), np.nan)
        reproject(a, b, src_transform=r.transform, src_crs=r.crs, dst_transform=T, dst_crs='EPSG:3857',
                  resampling=Resampling.nearest, src_nodata=np.nan, dst_nodata=np.nan)
        x0, y1 = T * (0, 0); x1, y0 = T * (W, H)
        w, s, e, n = transform_bounds('EPSG:3857', 'EPSG:4326', x0, y0, x1, y1)
        return b, [round(w, 6), round(s, 6), round(e, 6), round(n, 6)]

def save(id_, rgba, bounds):
    Image.fromarray(rgba, 'RGBA').save(f'{OUT}/{id_}.png', optimize=True)
    return f'layers/{id_}.png'

def cont(id_, path, cm, vmin, vmax, en, ar, group, unit='', labels=None, log=False, weight=None, desc=None, alpha=235):
    b, bounds = warp(path)
    v = np.log10(np.maximum(b, 1e-6)) if log else b
    lo, hi = (np.log10(vmin), np.log10(vmax)) if log else (vmin, vmax)
    t = np.clip((v - lo) / (hi - lo), 0, 1)
    rgba = (cm(np.nan_to_num(t)) * 255).astype('uint8'); rgba[..., 3] = np.where(np.isnan(b), 0, alpha)
    stops = [hexs(cm(i / 4)) for i in range(5)]
    CAT['rasters'].append(dict(id=id_, en=en, ar=ar, g=group, src=save(id_, rgba, bounds), b=bounds, kind='c', stops=stops,
                               lab=labels or [f'{vmin:g}', f'{vmax:g}'], unit=unit, w=weight, d=desc))

def classes(id_, path, table, en, ar, group, alpha=235, desc=None):
    b, bounds = warp(path)
    rgba = np.zeros(b.shape + (4,), 'uint8')
    for val, col, *_ in table:
        m = b == val; c = mpl.colors.to_rgb(col)
        rgba[m] = [int(c[0] * 255), int(c[1] * 255), int(c[2] * 255), alpha]
    CAT['rasters'].append(dict(id=id_, en=en, ar=ar, g=group, src=save(id_, rgba, bounds), b=bounds, kind='k',
                               cls=[dict(c=c, en=e, ar=a) for _, c, e, a in table], d=desc))

# ---------- AHP criteria (0-1, worst -> best) ----------
crit = {r['Code']: r for r in pyogrio.read_dataframe(GDB, layer='Criteria_Weights', read_geometry=False).to_dict('records')}
AR = {'C1': 'البعد عن التجمعات السكنية', 'C2': 'عدد السكان ضمن 5 كم', 'C3': 'البعد عن المدارس والمستشفيات', 'C4': 'تعرّض السكان المرجَّح بالرياح',
      'C5': 'الحفاظ على الغطاء النباتي (NDVI/EVI)', 'C6': 'إمكانات الحاجز النباتي للغبار', 'C7': 'توافق استخدامات الأراضي والغطاء الأرضي',
      'C8': 'البعد عن الأودية ومناطق الفيضانات', 'C9': 'هشاشة المياه الجوفية', 'C10': 'القرب من الحجر الجيري والمحاجر', 'C11': 'الملاءمة الجيولوجية',
      'C12': 'الوصول إلى الطرق الرئيسية', 'C13': 'الوصول إلى شبكة الكهرباء', 'C14': 'الوصول إلى السكك الحديدية', 'C15': 'الوصول إلى إمدادات المياه',
      'C16': 'الانحدار', 'C17': 'الارتفاع', 'C18': 'وعورة التضاريس (TRI)'}
for i in range(1, 19):
    c = f'C{i}'; r = crit[c]
    cont(f'crit_{c}', f'{RD}/05_Criteria_0to1/Crit_{c}.tif', SUITCM, 0, 1, f'{c} · {r["Criterion"]}', f'{c} · {AR[c]}', 'ahp',
         labels=['0 worst', '1 best'], weight=round(float(r['AHP_weight']), 4), desc=r['Group_'])

# ---------- model outputs ----------
cont('suit_S', f'{RD}/06_Suitability/Suitability_S.tif', SUITCM, 0.3, 0.77, 'Suitability index S (weighted overlay)', 'مؤشر الملاءمة S (التراكب الموزون)', 'model', labels=['0.30', '0.77'])
classes('suit_cls', f'{RD}/06_Suitability/Suitability_Class.tif',
        [(1, '#e0301e', '1 very low', '1 منخفضة جدًا'), (2, '#f39021', '2 low', '2 منخفضة'), (3, '#f6c500', '3 moderate', '3 متوسطة'),
         (4, '#8cc43f', '4 high', '4 مرتفعة'), (5, '#2e9d3a', '5 very high', '5 مرتفعة جدًا')], 'Suitability class (feasible land)', 'فئة الملاءمة (الأراضي القابلة للبناء)', 'model')
classes('excl', f'{RD}/06_Suitability/Exclusion_S2.tif', [(1, '#7a1f2b', 'Excluded (planning mask)', 'مستبعدة (قناع التخطيط)'), (0, '#d9e3c8', 'Feasible', 'قابلة للبناء')],
        'Exclusion mask', 'قناع الاستبعاد', 'model', alpha=170)
cont('expo', f'{RD}/04_Exposure/Exposure_Existing.tif', EXPCM, 0, 100, 'Wind-weighted exposure, existing plant', 'التعرّض المرجَّح بالرياح، المصنع الحالي', 'model', labels=['0', '100'])
cont('pei', f'{RD}/04_Exposure/PEI_potential.tif', EXPCM, 20, 2400, 'Population exposure index (PEI) potential', 'مؤشر تعرّض السكان المحتمل (PEI)', 'model', labels=['20', '2,400'], log=True)

# ---------- vegetation (Sentinel-2 L2A 2025) ----------
cont('ndvi', f'{RD}/02_Vegetation/NDVI.tif', VEGCM, -0.05, 0.6, 'NDVI, Sentinel-2 2025', 'مؤشر NDVI، Sentinel-2 لعام 2025', 'veg', labels=['−0.05', '0.60'])
cont('evi', f'{RD}/02_Vegetation/EVI.tif', VEGCM, -0.05, 0.5, 'EVI, Sentinel-2 2025', 'مؤشر EVI، Sentinel-2 لعام 2025', 'veg', labels=['−0.05', '0.50'])
cont('vegbuf', f'{RD}/02_Vegetation/VegBuffer_potential.tif', VEGCM, 0, 0.2, 'Vegetation dust-buffer potential', 'إمكانات الحاجز النباتي للغبار', 'veg', labels=['0', '0.20'])

# ---------- terrain, land cover, population ----------
cont('dem', f'{RD}/01_Terrain/DEM.tif', DEMCM, 0, 1300, 'Elevation (Copernicus GLO-30)', 'الارتفاع (Copernicus GLO-30)', 'terrain', unit='m', labels=['0 m', '1,300 m'])
cont('slope', f'{RD}/01_Terrain/Slope_pct.tif', mpl.colormaps['YlOrBr'], 0, 60, 'Slope', 'الانحدار', 'terrain', unit='%', labels=['0 %', '≥ 60 %'])
cont('hand', f'{RD}/01_Terrain/HAND.tif', mpl.colormaps['Blues_r'], 0, 30, 'Height above nearest drainage (HAND)', 'الارتفاع فوق أقرب مجرى (HAND)', 'terrain', unit='m', labels=['0 m', '≥ 30 m'])
classes('lulc', f'{RD}/03_LandCover_Population/WorldCover.tif',
        [(10, '#006400', 'Tree cover', 'غطاء شجري'), (20, '#ffbb22', 'Shrubland', 'شجيرات'), (30, '#ffff4c', 'Grassland', 'أعشاب'), (40, '#f096ff', 'Cropland', 'أراضٍ زراعية'),
         (50, '#fa0000', 'Built-up', 'مناطق مبنية'), (60, '#b4b4b4', 'Bare / sparse', 'أراضٍ جرداء'), (80, '#0064c8', 'Water', 'مياه')],
        'Land cover (ESA WorldCover 2021)', 'الغطاء الأرضي (ESA WorldCover 2021)', 'lulc', alpha=220)
cont('pop', f'{RD}/03_LandCover_Population/Population_WorldPop.tif', mpl.colormaps['magma_r'], 0.3, 16, 'Population per 30 m cell (WorldPop 2020)', 'السكان لكل خلية 30 م (WorldPop 2020)', 'lulc', labels=['0.3', '16'], log=True)

# ---------- vectors ----------
def vec(id_, layer, en, ar, group, style, tol=0, where=None, keep=(), dissolve=False):
    g = pyogrio.read_dataframe(GDB, layer=layer)
    if where is not None: g = g[where(g)]
    if dissolve: g = g.dissolve().explode(index_parts=False)
    if tol: g['geometry'] = g.geometry.simplify(tol)
    g = g[~g.geometry.is_empty].to_crs(4326)[[*keep, 'geometry']]
    g.to_file(f'{OUT}/{id_}.geojson', driver='GeoJSON', COORDINATE_PRECISION=5)
    CAT['vectors'].append(dict(id=id_, en=en, ar=ar, g=group, src=f'layers/{id_}.geojson', s=style, n=len(g)))

vec('roads', 'Roads_Main', 'Main roads', 'الطرق الرئيسية', 'infra', dict(t='line', c='#f6a623', w={'trunk': 2.4, 'primary': 1.9, 'secondary': 1.3, 'tertiary': .8}), tol=8, keep=['class', 'name'])
vec('power', 'Power_LineString', 'Power lines', 'خطوط الكهرباء', 'infra', dict(t='line', c='#b05cff', w=1.1, dash='4 3'), tol=10, keep=['class'])
vec('water', 'Water_Infrastructure_Polygon', 'Dams & water storage', 'السدود وخزانات المياه', 'infra', dict(t='poly', c='#3aa0ff', o=.55), tol=5, keep=['class'])
vec('industry', 'Industrial_Quarry_LandUse', 'Industrial land & quarries', 'الأراضي الصناعية والمحاجر', 'infra', dict(t='poly', c='#9aa3ab', o=.45, hatch=1), tol=10, keep=['class'])
vec('settle', 'Settlements', 'Settlements', 'التجمعات السكنية', 'recept', dict(t='poly', c='#e0301e', o=.18, line=1), tol=10)
vec('bldg', 'Buildings_Overture', 'Buildings (Overture Maps)', 'المباني (Overture Maps)', 'recept', dict(t='poly', c='#ff7a59', o=.85), tol=1, keep=['class'])
vec('schools', 'Schools_Hospitals', 'Schools & health facilities', 'المدارس والمرافق الصحية', 'recept', dict(t='point', c={'school': '#3aa0ff', 'health': '#ff4b6e'}), keep=['type'])
vec('park', 'Protected_Area', 'Wadi Wurayah National Park', 'محمية وادي الوريعة الوطنية', 'env', dict(t='poly', c='#2e9d3a', o=.16, line=1.6, dash='6 4'), tol=15)
vec('farms', 'Farms_Orchards', 'Farms & orchards', 'المزارع والبساتين', 'env', dict(t='poly', c='#8cc43f', o=.6), tol=5, keep=['class'])
vec('wadis', 'Wadis_Major', 'Major wadis (flow ≥ 10 km²)', 'الأودية الرئيسية (تدفق ≥ 10 كم²)', 'env', dict(t='poly', c='#5aa9e6', o=.5), tol=45, dissolve=True)
vec('vegbelts', 'Vegetation_Belts_pts', 'Vegetation belts (S-2)', 'الأحزمة النباتية (Sentinel-2)', 'env', dict(t='point', c='#2e9d3a', r='area_ha'), keep=['area_ha', 'ndvi'])
vec('exclmask', 'Exclusion_Mask_S2', 'Exclusion mask (planning)', 'قناع الاستبعاد (التخطيط)', 'model', dict(t='poly', c='#7a1f2b', o=.28), tol=35)
vec('footprints', 'Site_Footprints', 'Site footprints (1.2 km²)', 'مساحات المواقع (1.2 كم²)', 'model', dict(t='poly', c='#ffffff', o=.15, line=2), tol=3, keep=['site'])
vec('greenbelts', 'Proposed_GreenBelts', 'Proposed green belts', 'الأحزمة الخضراء المقترحة', 'model', dict(t='poly', c='#2e9d3a', o=.45, line=1), tol=3, keep=['site'])
json.dump(CAT, open(f'{OUT}/layers.json', 'w'), ensure_ascii=False, separators=(',', ':'))
print(len(CAT['rasters']), 'rasters', len(CAT['vectors']), 'vectors')
