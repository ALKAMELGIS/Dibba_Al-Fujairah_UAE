"""Stage 1: build 30 m criterion layers (real data) for Dibba + 10 km. Cache -> out2/layers.npz"""
import json, numpy as np, geopandas as gpd, pandas as pd, rasterio, duckdb
from rasterio.warp import reproject, Resampling
from rasterio.features import rasterize
from scipy import ndimage
from shapely import wkb
W='/home/claude/work'; RAW=f'{W}/raw'; O=f'{W}/out2'
import os; os.makedirs(O,exist_ok=True)
X0,X1,Y0,Y1=402000,448000,2790000,2845000; RES=30
NX=(X1-X0)//RES; NY=(Y1-Y0)//RES; T=rasterio.transform.from_origin(X0,Y1,RES,RES); CRS='EPSG:32640'
def warp(path,rs=Resampling.bilinear,dtype='float32',band=1,src_nodata=None):
    out=np.zeros((NY,NX),dtype)
    with rasterio.open(path) as s:
        reproject(rasterio.band(s,band),out,dst_transform=T,dst_crs=CRS,resampling=rs,src_nodata=src_nodata if src_nodata is not None else s.nodata,dst_nodata=0)
    return out
def edt(mask): return ndimage.distance_transform_edt(~mask)*RES/1000.0   # km
def ras(geoms,val=1,dtype='uint8',allt=True):
    geoms=[g for g in geoms if g is not None and not g.is_empty]
    if not geoms: return np.zeros((NY,NX),dtype)
    return rasterize([(g,val) for g in geoms],out_shape=(NY,NX),transform=T,fill=0,dtype=dtype,all_touched=allt)
def ov(name,where='1=1'):
    c=duckdb.connect(); df=c.execute(f"select * exclude(geometry), geometry from '{RAW}/ov_{name}.parquet' where {where}").df()
    g=gpd.GeoDataFrame(df.drop(columns='geometry'),geometry=[wkb.loads(bytes(b)) for b in df.geometry],crs=4326).to_crs(CRS); return g
L={}
# --- study area
Z=gpd.read_file('/home/claude/in/src/Dibba_Zone_Boundary.shp').to_crs(CRS)
L['study']=ras(Z.geometry,allt=False).astype(bool)
L['zone_id']=rasterize([(g,int(i)) for g,i in zip(Z.geometry,Z.pkZoneID)],out_shape=(NY,NX),transform=T,fill=-1,dtype='int16')
# --- terrain
dem=warp(f'{RAW}/dem_N25E056.tif'); dem[dem<-50]=0
L['dem']=dem
gy,gx=np.gradient(dem,RES); slope=np.hypot(gx,gy)*100; L['slope']=slope.astype('float32')      # percent
pad=np.pad(dem,1,mode='edge'); tri=np.zeros_like(dem)
for dy in (-1,0,1):
    for dx in (-1,0,1):
        if dx or dy: tri+=(pad[1+dy:1+dy+NY,1+dx:1+dx+NX]-dem)**2
L['tri']=np.sqrt(tri).astype('float32')                                                         # Riley et al. 1999 (m)
# --- hydrology (pysheds)
np.in1d=np.isin
from pysheds.grid import Grid
from pysheds.sview import Raster, ViewFinder
import pyproj; vf=ViewFinder(affine=T,shape=dem.shape,crs=pyproj.Proj('EPSG:32640'),nodata=np.float32(-9999))
grid=Grid(viewfinder=vf); r=Raster(dem.astype('float64'),viewfinder=vf)
pit=grid.fill_pits(r); dep=grid.fill_depressions(pit); fl=grid.resolve_flats(dep)
fdir=grid.flowdir(fl); acc=grid.accumulation(fdir)
acc_km2=np.array(acc)*RES*RES/1e6; L['acc_km2']=acc_km2.astype('float32')
streams=acc_km2>=1.0
hand=grid.compute_hand(fdir,fl,Raster((acc_km2>=1.0).astype('float32'),viewfinder=vf))
hand=np.array(hand,dtype='float32'); hand[~np.isfinite(hand)]=99; L['hand']=hand
L['wadi1']=streams; L['wadi10']=acc_km2>=10
# --- land cover
wc=warp(f'{RAW}/worldcover_10m.tif',Resampling.mode,'uint8'); L['wc']=wc
sea=(wc==80)&(dem<=2)
L['sea']=sea
lu=ov('land_use'); lu_cls=lu['class'].fillna('')
agri=lu[lu.subtype.isin(['agriculture','horticulture'])]
L['agri']=ras(agri.geometry).astype(bool)|(wc==40)
L['quarry']=ras(lu[lu['class']=='quarry'].geometry).astype(bool)
L['industrial_lu']=ras(lu[lu['class'].isin(['industrial'])].geometry).astype(bool)
L['military']=ras(lu[lu.subtype.isin(['military'])].geometry).astype(bool)
L['cemetery']=ras(lu[lu.subtype.isin(['cemetery'])].geometry).astype(bool)
L['res_lu']=ras(lu[lu.subtype=='residential'].geometry).astype(bool)
# buildings -> settlement density
b=ov('buildings'); bc=b.geometry.centroid
cnt=np.zeros((NY,NX),'float32')
cols=((bc.x-X0)//RES).astype(int); rows=((Y1-bc.y)//RES).astype(int); ok=(cols>=0)&(cols<NX)&(rows>=0)&(rows<NY)
np.add.at(cnt,(rows[ok],cols[ok]),1)
L['bld_cnt']=cnt
yy,xx=np.mgrid[-8:9,-8:9]; disk=(np.hypot(xx,yy)*RES<=250).astype('float32')
dens250=ndimage.convolve(cnt,disk,mode='constant')
settle=(dens250>=8)|L['res_lu']
settle=ndimage.binary_closing(settle,iterations=2)
L['settlement']=settle
L['bld_fp']=ras(b.geometry).astype(bool)
# receptors
pl=ov('places'); lu_s=lu[lu['class'].isin(['school','kindergarten'])|lu.subtype.isin(['education'])]
schools=list(lu_s.geometry.centroid)+list(pl[pl.cat.isin(['place_of_learning','college_university','elementary_school','high_school','school'])|pl.tax.fillna('').str.contains('school|kindergarten')].geometry)
hosp=list(lu[lu.subtype=='medical'].geometry.centroid)+list(pl[pl.cat.isin(['hospital','outpatient_care_facility'])].geometry)
L['school']=ras([g.buffer(30) for g in schools]).astype(bool); L['hospital']=ras([g.buffer(30) for g in hosp]).astype(bool)
gpd.GeoDataFrame({'type':['school']*len(schools)+['health']*len(hosp)},geometry=schools+hosp,crs=CRS).to_file(f'{O}/receptors.gpkg')
# --- infrastructure
seg=ov('segments')
major=seg[seg['class'].isin(['motorway','trunk','primary','secondary'])]
L['road_major']=ras(major.geometry).astype(bool)
L['rail']=ras(seg[seg.subtype=='rail'].geometry).astype(bool)
inf=ov('infrastructure')
pw=inf[(inf.subtype=='power')&inf['class'].isin(['power_line','power_tower','substation','plant','minor_line'])]
L['power']=ras([g.buffer(15) for g in pw.geometry]).astype(bool)
L['substation']=ras([g.buffer(30) for g in inf[(inf.subtype=='power')&inf['class'].isin(['substation','plant'])].geometry]).astype(bool)
wat=inf[inf['class'].isin(['water_tower','storage_tank','drinking_water','pipeline','dam'])]
L['water_inf']=ras([g.buffer(20) for g in wat.geometry]).astype(bool)
L['helipad']=ras([g.buffer(30) for g in inf[inf['class'].isin(['helipad','airport'])].geometry]).astype(bool)
# borders: international (Oman)
dv=ov('division_area',"subtype='country' and class='land'")
om=dv[dv.country=='OM']; L['oman']=ras(om.geometry,allt=False).astype(bool)
# --- population (WorldPop 2020 constrained, 100 m -> 30 m preserving totals)
pop=np.zeros((NY,NX),'float32')
for f in ['worldpop_are_2020.tif','worldpop_omn_2020.tif']:
    out=np.zeros((NY,NX),'float32')
    with rasterio.open(f'{RAW}/{f}') as s:
        d=s.read(1,window=rasterio.windows.from_bounds(55.95,25.15,56.55,25.80,s.transform)); tr=s.window_transform(rasterio.windows.from_bounds(55.95,25.15,56.55,25.80,s.transform))
        d=np.where(d<0,0,d).astype('float32')
        reproject(d,out,src_transform=tr,src_crs=s.crs,dst_transform=T,dst_crs=CRS,resampling=Resampling.sum,src_nodata=None)
    pop+=np.nan_to_num(out)
L['pop']=pop
# protected area: Al Wuraiah zone (proxy for Wadi Wurayah NP)
L['protected']=ras(Z[Z.NameEn=='AL WURAIAH'].geometry,allt=False).astype(bool)
np.savez_compressed(f'{O}/layers.npz',**L)
meta=dict(X0=X0,X1=X1,Y0=Y0,Y1=Y1,RES=RES,NX=NX,NY=NY,n_bld=int(len(b)),n_school=len(schools),n_health=len(hosp),
          pop_total_grid=float(pop.sum()),pop_study=float(pop[L['study']].sum()),n_major_road_segments=int(len(major)),n_power=int(len(pw)))
json.dump(meta,open(f'{O}/meta.json','w'),indent=1); print(meta)
