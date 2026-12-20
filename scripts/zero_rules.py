import json, math, numpy as np
from scipy.signal import fftconvolve
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.measure import label
from pyproj import Transformer
g=dict(np.load('/home/claude/work/outR/regional_grids.npz')); E5=json.load(open('/home/claude/work/rawR/era5_grid.json')); keys=list(E5)
X0,Y1,RES=368000,2872000,60; NY,NX=g['dem'].shape
xs=X0+RES*(np.arange(NX)+.5); ys=Y1-RES*(np.arange(NY)+.5); XX,YY=np.meshgrid(xs,ys)
tw=Transformer.from_crs(4326,32640,always_xy=True); ex_,ey_=tw.transform([float(k.split(',')[1]) for k in keys],[float(k.split(',')[0]) for k in keys])
_,near=cKDTree(np.c_[ex_,ey_]).query(np.c_[XX.ravel(),YY.ravel()]); near=near.reshape(NY,NX)
SECT=np.arange(16)*22.5
def co(a): return a[:NY//2*2,:NX//2*2].reshape(NY//2,2,NX//2,2).max((1,3))
def up(a): o=np.repeat(np.repeat(a,2,0),2,1); return np.pad(o,((0,NY-o.shape[0]),(0,NX-o.shape[1])),mode='edge')
def kern(F,calm,res=120,rmax=10,L=2.5):
    n=int(rmax*1000/res); a=np.arange(-n,n+1)*res; DX,DY=np.meshgrid(a,-a); d=np.hypot(DX,DY)/1000
    frm=((np.degrees(np.arctan2(DX,DY))+360)%360+180)%360; ang=np.zeros_like(d); Fn=np.array(F)/np.sum(F)
    for k in range(16): dd=np.abs(((frm-SECT[k])+180)%360-180); ang+=np.exp(-.5*(dd/22.5)**2)*Fn[k]
    e=((1-calm)*ang+calm/16)*np.exp(-d/L); e[d>rmax]=0; return e/e.max()
def sector(F,ra,rd,fmin,res=120):
    n=int(rd*1000/res); a=np.arange(-n,n+1)*res; DX,DY=np.meshgrid(a,-a); d=np.hypot(DX,DY)/1000; to=(np.degrees(np.arctan2(DX,DY))+360)%360; K=d<=ra
    for k,f in enumerate(F):
        if f>=fmin: tk=(SECT[k]+180)%360; dd=np.abs(((to-tk)+180)%360-180); K|=(dd<=22.5)&(d<=rd)
    return K.astype('float32')
recv=co((g['settle']|ndimage.binary_dilation(g['recep'],iterations=1)).astype('float32'))
rules={'E>=1% of max':lambda F,c:(kern(F,c)>=.01).astype('float32'),'E>=2%':lambda F,c:(kern(F,c)>=.02).astype('float32'),'E>=5%':lambda F,c:(kern(F,c)>=.05).astype('float32'),
       '3 km + 5 km (>=10%)':lambda F,c:sector(F,3,5,.10),'2 km + 5 km (>=10%)':lambda F,c:sector(F,2,5,.10),'3 km + 7 km (>=10%)':lambda F,c:sector(F,3,7,.10)}
for nm,fn in rules.items():
    hits=np.zeros((NY,NX),'float32')
    for i,k in enumerate(keys):
        m=near==i
        if m.any(): K=fn(E5[k]['F'],E5[k]['calm']); h=up(fftconvolve(recv,K[::-1,::-1],mode='same')); hits[m]=h[m]
    zf=(hits<.5)&g['feas']; lab=label(zf,connectivity=2); ar=np.bincount(lab.ravel())*RES*RES/1e6; ar[0]=0
    K0=fn(E5[keys[4]]['F'],E5[keys[4]]['calm'])
    print(f'{nm:22s} footprint≈{K0.sum()*0.0144:6.1f} km²  zero-feasible {zf.sum()*RES*RES/1e6:7.1f} km²  patches>=1.2: {(ar>=1.2).sum():3d}  largest {ar.max():5.2f}',flush=True)
    np.save(f'/home/claude/work/outR/hits_{nm.split()[0].replace(">=","ge").replace("%","")}_{nm.count("km")}.npy',hits)
