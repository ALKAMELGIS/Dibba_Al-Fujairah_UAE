"""Same dust-reach rule as the regional search (3 km all round + 5 km downwind in ERA5 sectors >=10 %),
restricted to the Dibba Al Fujairah municipal boundary. Receptors outside the boundary still count."""
import json, math, numpy as np, geopandas as gpd
from scipy import ndimage
from skimage.measure import label
from pyproj import Transformer
from shapely.geometry import Point
W='/home/claude/work'; g=dict(np.load(f'{W}/outR/regional_grids_z35.npz')); RJ=json.load(open(f'{W}/outR/regional_z35.json'))
X0,Y1,RES=368000,2872000,60; NY,NX=g['dem'].shape; A=RES*RES/1e6
xs=X0+RES*(np.arange(NX)+.5); ys=Y1-RES*(np.arange(NY)+.5)
names=RJ['excl_names']; bits=g['exbits']; EX={n:((bits>>i)&1).astype(bool) for i,n in enumerate(names)}
d=g['dibba']; land=d&~g['sea']; feas=g['feas']&d; zero=g['zero']; popin=g['popin']; hits=g['hits']
Z=gpd.read_file(f'{W}/in/src/Dibba_Zone_Boundary.shp') if False else gpd.read_file('/home/claude/in/src/Dibba_Zone_Boundary.shp')
ti=Transformer.from_crs(32640,4326,always_xy=True)
O={'rule':RJ['rule'],'dibba_km2':land.sum()*A,'feasible_km2':feas.sum()*A,'dustfree_land_km2':(zero&land).sum()*A,'dustfree_feasible_km2':(zero&feas).sum()*A,
   'dustfree_blocked_by':{n:float((EX[n]&zero&land).sum()*A) for n in names if (EX[n]&zero&land).any()}}
lab=label(zero&feas,connectivity=2); ar=np.bincount(lab.ravel())*A; ar[0]=0; O['dustfree_feasible_patches_km2']=sorted([round(float(a),3) for a in ar if a>0],reverse=True)[:5]
# dust-reach classes on Dibba land (residents reached), risk palette
br=[0.5,50,250,1000]; O['class_breaks_residents']=br
cls=np.digitize(popin,br); O['class_km2_feasible']={int(k):float(((cls==k)&feas).sum()*A) for k in range(5)}
O['class_km2_land']={int(k):float(((cls==k)&land).sum()*A) for k in range(5)}
# candidates: min residents reached anywhere on a 1.2 km2 footprint
NFP=int(1.2/A); R_=int(math.ceil(math.sqrt(NFP/math.pi)))
yy,xx=np.mgrid[-R_:R_+1,-R_:R_+1]; disk=(xx**2+yy**2)<=R_**2
lab=label(feas,connectivity=2); ar=np.bincount(lab.ravel())*A; ar[0]=0
edt=ndimage.distance_transform_edt(feas)*RES
r4=7; y4,x4=np.mgrid[-r4:r4+1,-r4:r4+1]; d4=(x4**2+y4**2)<=r4**2
fullfoot=feas&(edt>=200)
pmax=ndimage.maximum_filter(np.where(feas,popin,0),footprint=d4); Smean=ndimage.uniform_filter(np.where(feas,g['S'],0),2*R_+1)
score=np.where(fullfoot&(ar[lab]>=1.2),pmax-50*Smean,np.inf)   # residents first, suitability breaks ties
cands=[]; work=score.copy()
while len(cands)<5 and np.isfinite(work).any():
    k=int(np.argmin(work)); r0,c0=divmod(k,NX)
    cands.append(dict(r=r0,c=c0,x=float(xs[c0]),y=float(ys[r0]))); work[max(0,r0-50):r0+51,max(0,c0-50):c0+51]=np.inf  # 3 km spacing
EXS=json.load(open(f'{W}/out2/results.json'))['sites']; ref={s['id']:s for s in EXS}; P=ref['Existing']
def at(a,x,y): return float(a[int((Y1-y)//RES),int((x-X0)//RES)])
def foot(r0,c0):
    rr,cc=np.nonzero(lab==lab[r0,c0]); o=np.argsort(np.hypot(rr-r0,cc-c0))[:NFP]; m=np.zeros_like(feas); m[rr[o],cc[o]]=True; return m
out=[]
for i,q in enumerate(cands,1):
    fm=foot(q['r'],q['c']); mean=lambda a: float(a[fm].mean())
    lon,lat=ti.transform(q['x'],q['y']); zz=Z[Z.contains(Point(q['x'],q['y']))]
    out.append(dict(id=f'D{i}',x=q['x'],y=q['y'],lon=round(lon,5),lat=round(lat,5),zone=(zz.NameEn.iloc[0] if len(zz) else '—'),
        residents_reached_max=float(popin[fm].max()),residents_reached_centre=float(popin[q['r'],q['c']]),receptor_cells=float(hits[fm].max()),
        S=mean(g['S']),slope=mean(g['slope']),elev=mean(g['dem']),tri=mean(g['tri']),d_settle_km=float(g['dset'][q['r'],q['c']]),
        patch_km2=float(ar[lab[q['r'],q['c']]]),dist_plant_km=math.hypot(q['x']-P['x'],q['y']-P['y'])/1000,
        d_road_km=float(ndimage.distance_transform_edt(~g['road'])[q['r'],q['c']]*RES/1000)))
O['candidates']=out
O['reference']={k:dict(residents_reached=at(popin,s['x'],s['y']),S=at(g['S'],s['x'],s['y'])) for k,s in ref.items()}
fp=np.zeros_like(feas)
for q in out: fp|=foot(int((Y1-q['y'])//RES),int((q['x']-X0)//RES))
json.dump(O,open(f'{W}/outR/dibba_dustfree.json','w'),indent=1,default=float); np.savez_compressed(f'{W}/outR/dibba_dustfree.npz',cls=cls.astype('uint8'),fp=fp)
print(json.dumps({k:v for k,v in O.items() if k!='candidates'},indent=0,default=float))
for q in out: print({k:(round(v,3) if isinstance(v,float) else v) for k,v in q.items()})
