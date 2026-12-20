"""Permanent (future-proof) site test: dust-free under (a) stricter zone 3 km + 7 km downwind (>=10 %),
(b) settlements grown by 1 km, (c) contiguous dust-free feasible land >= 3x footprint for expansion."""
import json, math, numpy as np
from scipy.signal import fftconvolve
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.measure import label
from pyproj import Transformer
W='/home/claude/work'; g=dict(np.load(f'{W}/outR/regional_grids_z35.npz')); RJ=json.load(open(f'{W}/outR/regional_z35.json'))
E5=json.load(open(f'{W}/rawR/era5_grid.json')); keys=list(E5)
X0,Y1,RES=368000,2872000,60; NY,NX=g['dem'].shape; A=RES*RES/1e6
xs=X0+RES*(np.arange(NX)+.5); ys=Y1-RES*(np.arange(NY)+.5); XX,YY=np.meshgrid(xs,ys)
tw=Transformer.from_crs(4326,32640,always_xy=True); ti=Transformer.from_crs(32640,4326,always_xy=True)
ex_,ey_=tw.transform([float(k.split(',')[1]) for k in keys],[float(k.split(',')[0]) for k in keys])
_,near=cKDTree(np.c_[ex_,ey_]).query(np.c_[XX.ravel(),YY.ravel()]); near=near.reshape(NY,NX)
SECT=np.arange(16)*22.5
def co(a): return a[:NY//2*2,:NX//2*2].reshape(NY//2,2,NX//2,2).max((1,3))
def up(a): o=np.repeat(np.repeat(a,2,0),2,1); return np.pad(o,((0,NY-o.shape[0]),(0,NX-o.shape[1])),mode='edge')
def sector(F,ra,rd,fmin,res=120):
    n=int(rd*1000/res); a=np.arange(-n,n+1)*res; DX,DY=np.meshgrid(a,-a); d=np.hypot(DX,DY)/1000; to=(np.degrees(np.arctan2(DX,DY))+360)%360; K=d<=ra
    for k,f in enumerate(F):
        if f>=fmin: tk=(SECT[k]+180)%360; dd=np.abs(((to-tk)+180)%360-180); K|=(dd<=22.5)&(d<=rd)
    return K.astype('float32')
def hits_for(recv,ra,rd,fmin=.10):
    h=np.zeros((NY,NX),'float32'); r2=co(recv.astype('float32'))
    for i,k in enumerate(keys):
        m=near==i
        if m.any(): hh=up(fftconvolve(r2,sector(E5[k]['F'],ra,rd,fmin)[::-1,::-1],mode='same')); h[m]=hh[m]
    return h
settle,recep,feas=g['settle'],g['recep'],g['feas']
recv_now=settle|ndimage.binary_dilation(recep,iterations=1)
grow=ndimage.binary_dilation(settle,iterations=17)&~g['sea']          # +1 km urban growth
recv_fut=grow|ndimage.binary_dilation(recep,iterations=17)
tests={'T1 now, 3+5 km':g['zero'],'T2 now, 3+7 km':hits_for(recv_now,3,7)<.5,'T3 grown +1 km, 3+5 km':hits_for(recv_fut,3,5)<.5,'T4 grown +1 km, 3+7 km':None}
tests['T4 grown +1 km, 3+7 km']=hits_for(recv_fut,3,7)<.5
O={'tests_km2':{k:float((v&feas).sum()*A) for k,v in tests.items()}}
perm=tests['T3 grown +1 km, 3+5 km']&feas
lab=label(perm,connectivity=2); ar=np.bincount(lab.ravel())*A; ar[0]=0
O['perm_patches_km2']=sorted([round(float(a),2) for a in ar if a>=1.2],reverse=True)
# permanent site: largest robust patch >=3.6 km2, best S in its interior (>=500 m from patch edge)
edt=ndimage.distance_transform_edt(perm)*RES
road_km=ndimage.distance_transform_edt(~g['road'])*RES/1000; rail_km=ndimage.distance_transform_edt(~g['rail'])*RES/1000
cand=[]
for i in np.argsort(-ar):
    if ar[i]<3.6: break
    m=(lab==i)&(edt>=500); 
    if not m.any(): m=(lab==i)&(edt>=edt[lab==i].max()*.6)
    sc=np.where(m,ndimage.uniform_filter(np.where(perm,g['S'],0),19),-1); k=int(np.argmax(sc)); r0,c0=divmod(k,NX)
    lon,lat=ti.transform(xs[c0],ys[r0])
    cand.append(dict(patch=int(i),patch_km2=float(ar[i]),x=float(xs[c0]),y=float(ys[r0]),lon=round(lon,5),lat=round(lat,5),S=float(sc[r0,c0]),
                     edge_margin_km=float(edt[r0,c0]/1000),d_settle_km=float(g['dset'][r0,c0]),d_road_km=float(road_km[r0,c0]),d_rail_km=float(rail_km[r0,c0]),
                     slope=float(g['slope'][r0,c0]),elev=float(g['dem'][r0,c0])))
O['perm_candidates']=cand
P=json.load(open(f'{W}/out2/results.json'))['sites'][0]
for c in cand: c['dist_plant_km']=math.hypot(c['x']-P['x'],c['y']-P['y'])/1000
# which regional R-sites pass each test
O['R_tests']={q['id']:{t:bool(v[int((Y1-q['y'])//RES),int((q['x']-X0)//RES)]) for t,v in tests.items()} for q in RJ['candidates']}
json.dump(O,open(f'{W}/outR/future.json','w'),indent=1,default=float)
np.savez_compressed(f'{W}/outR/future.npz',perm=perm,grow=grow,t2=tests['T2 now, 3+7 km'],t3=tests['T3 grown +1 km, 3+5 km'],lab=lab.astype('int32'))
print(json.dumps(O,indent=1,default=float)[:3000])
