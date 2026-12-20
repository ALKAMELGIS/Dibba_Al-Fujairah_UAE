"""Stage 3: hexagon aggregation (400 m), hexagon risk matrix, urban change, rasters + GDB v2."""
import json, os, shutil, numpy as np, pandas as pd, geopandas as gpd, rasterio
from rasterio.features import rasterize
W='/home/claude/work'; O=f'{W}/out2'; RAW=f'{W}/raw'
R=json.load(open(f'{O}/results.json')); M=json.load(open(f'{O}/meta.json'))
L=dict(np.load(f'{O}/layers.npz')); G=dict(np.load(f'{O}/results_grids.npz'))
X0,Y1,RES,NX,NY=M['X0'],M['Y1'],M['RES'],M['NX'],M['NY']; T=rasterio.transform.from_origin(X0,Y1,RES,RES); CRS=32640
H=gpd.read_file(f'{W}/out/hexagons.gpkg')[['hex_id','zone','zclass','geometry']]
idx=rasterize([(g,i+1) for i,g in enumerate(H.geometry)],out_shape=(NY,NX),transform=T,fill=0,dtype='int32')
def agg(a,how='mean'):
    a=np.nan_to_num(a.astype('float64')); n=np.bincount(idx.ravel(),minlength=len(H)+1)
    s=np.bincount(idx.ravel(),weights=a.ravel(),minlength=len(H)+1)
    return (s/np.maximum(n,1))[1:] if how=='mean' else s[1:]
H['pop']=agg(L['pop'],'sum'); H['E']=agg(G['E']); H['S']=agg(np.where(G['excl'],np.nan,G['S']))
H['feas_frac']=agg((~G['excl']).astype(float)); H['ndvi']=agg(G['ndvi30']); H['evi']=agg(G['evi30'])
H['slope']=agg(L['slope']); H['elev']=agg(L['dem']); H['tri']=agg(L['tri']); H['PEI_pot']=agg(G['PEI'])
H['settle_frac']=agg(L['settlement'].astype(float)) if 'settlement' in L else 0
for k in R['criteria']: H[k]=agg(G[k])
BR=R['suit_breaks']
H['S_class']=np.where(H.feas_frac<0.5,0,np.digitize(H.S.fillna(0),BR)+1)
H['E_cls']=np.where(H.E<1,0,np.clip(np.digitize(H.E,[1,5,15,35,60]),1,5))
H['lik']=H.E_cls
H['imp']=np.where(H['pop']<1,0,np.clip(np.digitize(H['pop'],[10,50,200,800])+1,1,5))
H['risk_score']=H.lik*H.imp
def cat(s): return 0 if s==0 else 1 if s<=4 else 2 if s<=9 else 3 if s<=14 else 4
H['risk_cat']=H.risk_score.map(cat)
RM=np.zeros((5,5),int); RP=np.zeros((5,5))
for l,i,p in zip(H.lik,H.imp,H['pop']):
    if l>0 and i>0: RM[l-1,i-1]+=1; RP[l-1,i-1]+=p
R['hex']=dict(n=int(len(H)),risk_matrix=RM.tolist(),risk_pop=RP.round(0).tolist(),
   risk_cat_n={int(c):int((H.risk_cat==c).sum()) for c in range(5)},risk_cat_pop={int(c):float(H.loc[H.risk_cat==c,'pop'].sum()) for c in range(5)},
   E_cls_pop={int(c):float(H.loc[H.E_cls==c,'pop'].sum()) for c in range(6)},pop_total=float(H['pop'].sum()))
# ---- urban change 2018 -> 2025 (NDBI/NDVI built-up rule) if available
if os.path.exists(f'{RAW}/s2_base_swir16.tif'):
    def bu(tag):
        r=lambda b: rasterio.open(f'{RAW}/s2_{tag}_{b}.tif').read(1).astype('float32')/10000
        n,sw,rd=r('nir'),r('swir16'),r('red'); ok=(n>0)&(sw>0)
        if tag=='base':  # pre-2022 L2A without BOA offset
            pass
        ndbi=(sw-n)/(sw+n+1e-6); ndvi=(n-rd)/(n+rd+1e-6)
        return ok&(ndbi>0.02)&(ndvi<0.2)
    wc10=rasterio.open(f'{RAW}/worldcover_10m.tif').read(1)
    b0,b1=bu('base'),bu('now'); built=(wc10==50)
    gain=b1&~b0&~(wc10==80)
    # restrict to WorldCover built & buildings vicinity to avoid bare-soil false positives
    from scipy import ndimage
    set10=np.repeat(np.repeat(L['settlement'],3,0),3,1); sl10=np.repeat(np.repeat(L['slope']<12,3,0),3,1)
    h0=min(gain.shape[0],set10.shape[0]); w0=min(gain.shape[1],set10.shape[1])
    gain=gain[:h0,:w0]; b1=b1[:h0,:w0]; built=built[:h0,:w0]
    near_b=ndimage.binary_dilation(set10[:h0,:w0]|built,iterations=30)&sl10[:h0,:w0]
    gain=gain&near_b; gain=ndimage.binary_opening(gain,iterations=1)
    st10=np.repeat(np.repeat(L['study'],3,0),3,1); h=min(gain.shape[0],st10.shape[0]); w=min(gain.shape[1],st10.shape[1]); st10=st10[:h,:w]; gain=gain[:h,:w]; b1=b1[:h,:w]; near_b=near_b[:h,:w]
    px,py=405000,0
    yy,xx=np.nonzero(gain&st10); gx=X0+(xx+.5)*10; gy=Y1-(yy+.5)*10
    plant=[s for s in R['sites'] if s['id']=='Existing'][0]
    dd=np.hypot(gx-plant['x'],gy-plant['y'])/1000
    hist=np.histogram(dd,bins=[0,2,4,6,8,10,15,25])[0]*100/1e4
    R['urban_change']=dict(gain_ha=float(len(gx)*100/1e4),hist_ha=hist.tolist(),bins=[0,2,4,6,8,10,15,25],
        built_2025_ha=float((b1&st10&near_b).sum()*100/1e4))
    np.save(f'{O}/urban_gain10.npy',gain)
json.dump(R,open(f'{O}/results.json','w'),indent=1,default=float)
H.to_file(f'{O}/hex2.gpkg',driver='GPKG')
print(R['hex']['risk_matrix'],R['hex']['risk_cat_pop'],R.get('urban_change'))
