"""Stage 2: vegetation, criteria, hierarchical AHP, exclusion mask, suitability, sites, exposure, windbreaks, sensitivity, hex risk.
Real data: Copernicus GLO-30, Sentinel-2 L2A 2025, ESA WorldCover 2021, WorldPop 2020, ERA5 2015-2024, Overture Maps 2026-12, Macrostrat."""
import json, math, numpy as np, pandas as pd, geopandas as gpd, rasterio
from rasterio.warp import reproject, Resampling
from scipy import ndimage
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree
from shapely.geometry import Point, Polygon
from skimage.measure import label, regionprops
W='/home/claude/work'; RAW=f'{W}/raw'; O=f'{W}/out2'
L=dict(np.load(f'{O}/layers.npz')); M=json.load(open(f'{O}/meta.json'))
X0,Y1,RES,NX,NY=M['X0'],M['Y1'],M['RES'],M['NX'],M['NY']
T=rasterio.transform.from_origin(X0,Y1,RES,RES); CRS='EPSG:32640'
xs=X0+RES*(np.arange(NX)+.5); ys=Y1-RES*(np.arange(NY)+.5)
study=L['study']
def km(mask): return ndimage.distance_transform_edt(~mask)*RES/1000.0
def lin(x,a,b): return np.clip((x-a)/(b-a),0,1)
def rc(x,y): return int((Y1-y)//RES), int((x-X0)//RES)
R={}
import os
SLMAX=float(os.environ.get('SLMAX','25'))
# ================= Sentinel-2 vegetation (10 m) =================
def rd(b): return rasterio.open(f'{RAW}/s2_now_{b}.tif').read(1).astype('float32')/10000
red,nir,blue=rd('red'),rd('nir'),rd('blue'); sw=rd('swir16')
ok=(red>0)&(nir>0)
ndvi=np.where(ok,(nir-red)/(nir+red+1e-6),np.nan).astype('float32')
evi=np.where(ok,2.5*(nir-red)/(nir+6*red-7.5*blue+1),np.nan).astype('float32'); evi=np.clip(evi,-1,1)
ndbi=np.where(ok,(sw-nir)/(sw+nir+1e-6),np.nan).astype('float32')
del red,blue,sw
wc10=rasterio.open(f'{RAW}/worldcover_10m.tif').read(1)
water10=(wc10==80)
vegcls=np.zeros(ndvi.shape,'uint8')
vegcls[(ndvi>=0.15)&~water10]=1; vegcls[(ndvi>=0.25)&~water10]=2; vegcls[(ndvi>=0.40)&~water10]=3
T10=rasterio.transform.from_origin(X0,Y1,10,10)
def to30(a,how='mean'):
    h,w=a.shape; a=a[:h//3*3,:w//3*3].reshape(h//3,3,w//3,3)
    r=np.nanmean(a,axis=(1,3)) if how=='mean' else np.nanmax(a,axis=(1,3))
    out=np.full((NY,NX),np.nan,'float32'); out[:r.shape[0],:r.shape[1]]=r[:NY,:NX]; return out
ndvi30=to30(ndvi); evi30=to30(evi); veg30=to30((vegcls>=2).astype('float32'))
dense30=to30((vegcls>=3).astype('float32'))
# --- vegetation belts (10 m)
veg25=ndimage.binary_closing(vegcls>=2,iterations=1)
lab=label(veg25,connectivity=2)
props=regionprops(lab,intensity_image=np.nan_to_num(ndvi))
dt=ndimage.distance_transform_edt(veg25)*10
belts=[]
for p in props:
    if p.area<50: continue
    sl=p.slice; m=lab[sl]==p.label; d=dt[sl][m]
    width_mean=float(2*d.mean()); width_max=float(2*d.max())
    length=float(p.major_axis_length*10)
    cy,cx=p.centroid; x=X0+(cx+.5)*10; y=Y1-(cy+.5)*10
    belts.append(dict(id=int(p.label),area_ha=p.area*100/1e4,ndvi=float(p.mean_intensity),width_mean_m=width_mean,width_max_m=width_max,
                      length_m=length,solidity=float(p.solidity),orient_deg=float((90-math.degrees(p.orientation))%180),x=x,y=y))
B=pd.DataFrame(belts)
B['effective']=(B.width_mean_m>=20)&(B.ndvi>=0.30)&(B.area_ha>=1.0)
# ================= geology (Macrostrat points -> nearest) =================
G=json.load(open(f'{RAW}/geology_pts.json'))
from pyproj import Transformer
tr=Transformer.from_crs(4326,32640,always_xy=True)
gx,gy=tr.transform([p['lon'] for p in G],[p['lat'] for p in G])
glab=np.array([ (p['units'][0][2] if p['units'] else '') for p in G])
code={'sedimentary rocks':1,'intrusive igneous rocks':2,'':0}
gcode=np.array([code.get(s,0) for s in glab])
XX,YY=np.meshgrid(xs,ys)
tree=cKDTree(np.c_[gx,gy]); _,ii=tree.query(np.c_[XX.ravel(),YY.ravel()])
geo=gcode[ii].reshape(NY,NX); land=~L['sea']
geo=np.where((geo==0)&land,3,geo)            # land with no unit -> Quaternary/coastal (unclassified)
L['geo']=geo
# ================= wind (ERA5) =================
d=json.load(open(f'{RAW}/era5_plant.json'))['hourly']
spd=np.array(d['wind_speed_10m'],float); dirn=np.array(d['wind_direction_10m'],float); okw=np.isfinite(spd)&np.isfinite(dirn)
spd,dirn=spd[okw],dirn[okw]; tim=pd.to_datetime(np.array(d['time'])[okw])
calm=spd<0.5; sect=((dirn+11.25)//22.5).astype(int)%16
F=np.bincount(sect[~calm],minlength=16)/len(spd); CALM=float(calm.mean())
SECT=np.arange(16)*22.5
seasons={'DJF':[12,1,2],'MAM':[3,4,5],'JJA':[6,7,8],'SON':[9,10,11]}
FS={}
for s,ms in seasons.items():
    m=np.isin(tim.month,ms); c=spd[m]<0.5; FS[s]=(np.bincount(sect[m][~c],minlength=16)/m.sum()).tolist()
spd_sect=[float(spd[(sect==k)&~calm].mean()) for k in range(16)]
R['wind']=dict(F=F.tolist(),calm=CALM,mean_spd=float(spd.mean()),p90=float(np.percentile(spd,90)),seasonal=FS,spd_sect=spd_sect,
               seasonal_spd={s:float(spd[np.isin(tim.month,ms)].mean()) for s,ms in seasons.items()},n_hours=int(len(spd)))
Fn=F/F.sum()
LDEC=2.5; RMAX=10.0; SIG=22.5
def kgrid(res,f=Fn,calm=CALM,rmax=RMAX):
    n=int(rmax*1000/res); a=np.arange(-n,n+1)*res; DX,DY=np.meshgrid(a,-a)
    d=np.hypot(DX,DY)/1000; frm=((np.degrees(np.arctan2(DX,DY))+360)%360+180)%360
    ang=np.zeros_like(d)
    for k in range(16):
        dd=np.abs(((frm-SECT[k])+180)%360-180); ang+=np.exp(-0.5*(dd/SIG)**2)*f[k]
    ang/=(SIG*math.sqrt(2*math.pi)/22.5)
    e=((1-calm)*ang+calm/16)*np.exp(-d/LDEC); e[d>rmax]=0; return e
pop=L['pop']
# coarsen to 90 m for FFT exposure potential
def coarse(a,f=3,how='sum'):
    h,w=a.shape; a=a[:h//f*f,:w//f*f].reshape(h//f,f,w//f,f); return a.sum((1,3)) if how=='sum' else a.mean((1,3))
pop90=coarse(pop); K90=kgrid(90)
PEI90=fftconvolve(pop90,K90[::-1,::-1],mode='same')
PEI=np.repeat(np.repeat(PEI90,3,0),3,1); PEI=np.pad(PEI,((0,NY-PEI.shape[0]),(0,NX-PEI.shape[1])),mode='edge')
L['PEI']=PEI.astype('float32')
disk5=(np.hypot(*np.meshgrid(np.arange(-56,57),np.arange(-56,57)))*90<=5000).astype('float32')
P5=fftconvolve(pop90,disk5,mode='same'); P5=np.repeat(np.repeat(P5,3,0),3,1); P5=np.pad(P5,((0,NY-P5.shape[0]),(0,NX-P5.shape[1])),mode='edge')
# vegetation-buffer potential: wind-weighted ring 0.3-3 km of vegetation fraction in transport directions
Kr=kgrid(90,rmax=3.0); n=Kr.shape[0]//2; a=np.arange(-n,n+1)*90; DXr,DYr=np.meshgrid(a,-a); Kr[np.hypot(DXr,DYr)<300]=0; Kr/=Kr.sum()
veg90=coarse(np.nan_to_num(veg30),how='mean')
VB=fftconvolve(veg90,Kr[::-1,::-1],mode='same'); VB=np.repeat(np.repeat(VB,3,0),3,1); VB=np.pad(VB,((0,NY-VB.shape[0]),(0,NX-VB.shape[1])),mode='edge')
# ================= distances =================
settle0=L['settlement']|(L['wc']==50)|(ndimage.uniform_filter(L['pop'],5)*1>=0.6)
settle0=ndimage.binary_closing(settle0,iterations=2)
_lab=label(settle0); _a=np.bincount(_lab.ravel()); settle=settle0&(_a[_lab]>=25)   # >= 2.25 ha
L['settlement']=settle
d_set=km(settle); d_sch=km(L['school']|L['hospital'])
d_w10=km(L['wadi10']); d_road=km(L['road_major']); d_pow=km(L['power']); d_rail=km(L['rail']) if L['rail'].any() else np.full((NY,NX),40.0)
d_wat=km(L['water_inf']); d_prot=km(L['protected']); d_sea=km(L['sea'])
d_sed=km(geo==1); d_quar=km(L['quarry'])
ndvi600=ndimage.uniform_filter(np.nan_to_num(ndvi30),size=41)
wc=L['wc']
lulc_score=np.select([wc==60,wc==20,wc==30,wc==10,wc==40,wc==50,wc==80],[1.0,0.75,0.7,0.2,0.1,0.0,0.0],0.5).astype('float32')
lulc_score[L['agri']]=0.1; lulc_score[L['industrial_lu']|L['quarry']]=1.0
hand=L['hand']; slope=L['slope']
gwv=(1-lin(hand,2,20))*(1-lin(slope,5,20))
geo_score=np.select([geo==1,geo==3,geo==2],[1.0,0.7,0.5],0.5)
# ================= criteria =================
C={}
C['C1']=lin(d_set,1,6)
C['C2']=1-lin(P5,0,np.percentile(P5[study],95))
C['C3']=lin(d_sch,2,8)
C['C4']=1-lin(PEI,np.percentile(PEI[study],5),np.percentile(PEI[study],95))
C['C5']=1-lin(ndvi600,0.06,0.30)
C['C6']=lin(VB,0,np.percentile(VB[study],95))
C['C7']=lulc_score
C['C8']=np.minimum(lin(d_w10,0.2,1.5),lin(hand,2,15))
C['C9']=1-gwv
C['C10']=1-lin(np.minimum(d_sed,d_quar),0,12)
C['C11']=geo_score
C['C12']=1-lin(d_road,0.3,6)
C['C13']=1-lin(d_pow,0.3,6)
C['C14']=1-lin(d_rail,5,40)
C['C15']=1-lin(d_wat,0.5,8)
C['C16']=1-lin(slope,2,15)
C['C17']=1-lin(L['dem'],30,500)
C['C18']=1-lin(L['tri'],2,15)
NAMES={'C1':'Distance to settlements','C2':'Population within 5 km','C3':'Distance to schools & hospitals','C4':'Wind-weighted population exposure',
 'C5':'Vegetation preservation (NDVI/EVI)','C6':'Vegetation dust-buffer potential','C7':'Land use / land cover compatibility','C8':'Distance to wadis & flood zones',
 'C9':'Groundwater vulnerability','C10':'Limestone / quarry proximity','C11':'Geological suitability','C12':'Main-road access','C13':'Power-grid access',
 'C14':'Rail access','C15':'Water-supply access','C16':'Slope','C17':'Elevation','C18':'Terrain ruggedness (TRI)'}
GROUPS={'G1 Population & receptors':['C1','C2','C3'],'G2 Wind':['C4'],'G3 Vegetation':['C5','C6'],'G4 Land use / land cover':['C7'],
        'G5 Hydrology & flood':['C8','C9'],'G6 Geology & raw materials':['C10','C11'],'G7 Infrastructure':['C12','C13','C14','C15'],'G8 Terrain':['C16','C17','C18']}
INIT={'C1':13,'C2':9,'C3':5,'C4':12,'C5':4,'C6':5,'C7':8,'C8':7,'C9':3,'C10':8,'C11':4,'C12':6,'C13':3,'C14':1,'C15':2,'C16':5,'C17':2,'C18':3}
SA=[1/9,1/8,1/7,1/6,1/5,1/4,1/3,1/2,1,2,3,4,5,6,7,8,9]
def saaty(r): return min(SA,key=lambda v:abs(math.log(v)-math.log(r)))
RI={1:0,2:0,3:.58,4:.90,5:1.12,6:1.24,7:1.32,8:1.41,9:1.45}
def ahp(ws):
    n=len(ws); Mx=np.array([[1 if i==j else saaty(ws[i]/ws[j]) for j in range(n)] for i in range(n)])
    for i in range(n):
        for j in range(i): Mx[i,j]=1/Mx[j,i]
    if n==1: return Mx,np.array([1.0]),1.0,0.0,0.0
    ev,vec=np.linalg.eig(Mx); k=np.argmax(ev.real); w=np.abs(vec[:,k].real); w/=w.sum(); lm=ev[k].real; ci=(lm-n)/(n-1); cr=ci/RI[n] if RI[n] else 0
    return Mx,w,lm,ci,cr
gw={g:sum(INIT[c] for c in cs) for g,cs in GROUPS.items()}
Mg,wg,lmg,cig,crg=ahp(list(gw.values()))
AHP={'groups':dict(names=list(gw),init=list(gw.values()),matrix=Mg.round(4).tolist(),w=wg.tolist(),lmax=lmg,CI=cig,CR=crg),'local':{}}
WF={}
for (g,cs),wgi in zip(GROUPS.items(),wg):
    Ml,wl,lml,cil,crl=ahp([INIT[c] for c in cs]); AHP['local'][g]=dict(criteria=cs,matrix=Ml.round(4).tolist(),w=wl.tolist(),lmax=lml,CI=cil,CR=crl)
    for c,w_ in zip(cs,wl): WF[c]=float(wgi*w_)
AHP['final']=WF; AHP['init']={c:v/100 for c,v in INIT.items()}
R['ahp']=AHP; R['criteria']=NAMES; R['groups']=GROUPS
keys=list(NAMES); Wv=np.array([WF[k] for k in keys])
# ================= exclusion mask =================
def buf(mask,m): return km(mask)*1000<=m
d_settle_m=d_set*1000; d_rec_m=d_sch*1000; d_prot_m=d_prot*1000; d_leg_m=km(L['military']|L['cemetery']|L['helipad'])*1000; d_om_m=km(L['oman'])*1000
SCN={'S1 Strict':dict(settle=1000,rec=2000,slope=25),'S2 Planning (mitigated)':dict(settle=500,rec=1000,slope=30)}
def exclusion(p):
    EX={f"Settlements + {p['settle']/1000:g} km":d_settle_m<=p['settle'],f"Schools & hospitals + {p['rec']/1000:g} km":d_rec_m<=p['rec'],
        'Protected area (Wadi Wurayah) + 500 m':d_prot_m<=500,'Water bodies & coast 500 m':buf(L['sea'],500)|(wc==80),
        'Flood zones (HAND ≤ 3 m near wadis ≥ 10 km²; wadi 100 m)':((hand<=3)&(d_w10<=0.3))|(d_w10<=0.1),
        'Legally restricted (military, cemetery, helipad + 500 m; Oman border 1 km)':(d_leg_m<=500)|(d_om_m<=1000),
        'Agricultural land & dense vegetation (NDVI ≥ 0.40)':L['agri']|(dense30>=0.5),f"Slope > {p['slope']} %":slope>p['slope']}
    ex=np.zeros((NY,NX),bool); km2={}
    for k,m in EX.items(): km2[k]=float((m&study).sum()*RES*RES/1e6); ex|=m
    return ex|~study, km2, EX
CS=np.stack([C[k] for k in keys]).astype('float32')
S=np.tensordot(Wv,CS,1); S=np.where(study,S,np.nan)
BR=[0.55,0.60,0.64,0.67]; R['suit_breaks']=BR
AREQ=1.2; rp=math.sqrt(AREQ*1e6/math.pi)
rr=int(rp//RES); yy,xx=np.mgrid[-rr:rr+1,-rr:rr+1]; dsk=(np.hypot(xx,yy)<=rr).astype('float32')
r3=10; yy3,xx3=np.mgrid[-r3:r3+1,-r3:r3+1]; dsk3=(np.hypot(xx3,yy3)<=r3).astype('float32')
R['scen']={}
for sn,p in SCN.items():
    ex,km2,EXd=exclusion(p); feas=study&~ex
    Scls_=np.where(feas,np.digitize(S,BR)+1,0)
    hi=feas&(Scls_>=3); lab_=label(hi,connectivity=2); ar=np.bincount(lab_.ravel())*RES*RES/1e6; ar[0]=0
    edtm=ndimage.distance_transform_edt(hi)*RES
    big=[i for i in np.argsort(-ar) if ar[i]>=AREQ]
    Sf=fftconvolve(np.nan_to_num(np.where(hi,S,0)),dsk3,mode='same')/dsk3.sum()
    st=[]
    for i in big:
        m=(lab_==i)&(edtm>=200)
        if not m.any(): continue
        cand_=np.where(m,Sf,-1); 
        while True:
            k=int(np.argmax(cand_)); r_,c_=divmod(k,NX)
            if cand_[r_,c_]<0: break
            x,y=xs[c_],ys[r_]
            if all(math.hypot(x-q['x'],y-q['y'])>=3000 for q in st):
                st.append(dict(x=float(x),y=float(y),r=r_,c=c_,patch_km2=float(ar[i]),patch_id=int(i),width_max_m=float(2*edtm[r_,c_]))); 
                # allow a second site in very large patches
                if ar[i] < 2*AREQ+1: break
            cand_[max(0,r_-100):r_+101,max(0,c_-100):c_+101]=-1
            if len([q for q in st if q['patch_id']==i])>=2: break
    st=sorted(st,key=lambda q:-Sf[q['r'],q['c']])[:5]
    R['scen'][sn]=dict(params=p,excl_km2=km2,excluded_total=float((ex&study).sum()*RES*RES/1e6),feasible_km2=float(feas.sum()*RES*RES/1e6),
        suit_km2={int(c):float(((Scls_==c)&study).sum()*RES*RES/1e6) for c in range(6)},patches_ge_areq=int(len(big)),
        largest_patch_km2=float(ar.max()),n_sites=len(st))
    R['scen'][sn]['sites_xy']=[(q['x'],q['y'],q['patch_km2']) for q in st]
    if sn.startswith('S1'): excl_s1,Scls_s1,lab_s1=ex,Scls_,lab_
    else: excl,Scls,feas,lab4,EXD,sites=ex,Scls_,feas,lab_,EXd,st
R['exclusion_km2']=R['scen']['S2 Planning (mitigated)']['excl_km2']; R['suit_km2']=R['scen']['S2 Planning (mitigated)']['suit_km2']
R['study_km2']=float(study.sum()*RES*RES/1e6)
print({k:(v['feasible_km2'],v['patches_ge_areq'],v['largest_patch_km2'],v['n_sites']) for k,v in R['scen'].items()},flush=True)
# existing plant & footprint
from pyproj import Transformer as Tf
px,py=Tf.from_crs(4326,32640,always_xy=True).transform(56.227117,25.552896)
import duckdb
from shapely import wkb
con=duckdb.connect(); df=con.execute(f"select class, geometry from '{RAW}/ov_land_use.parquet' where class in ('industrial','quarry')").df()
LU=gpd.GeoDataFrame(df.drop(columns='geometry'),geometry=[wkb.loads(bytes(b)) for b in df.geometry],crs=4326).to_crs(CRS)
pp=Point(px,py); near=LU[LU.distance(pp)<1500].copy(); near['d']=near.distance(pp)
foot=near[near['class']=='industrial'].sort_values('d').head(1)
R['plant_footprint_ha']=float(foot.area.iloc[0]/1e4) if len(foot) else None
R['quarries_within_3km_ha']=float(near[near['class']=='quarry'].area.sum()/1e4)
pr,pc=rc(px,py)
allS=[dict(id='Existing',x=px,y=py,r=pr,c=pc,S_disk=float(fftconvolve(np.nan_to_num(S),dsk,mode='same')[pr,pc]/dsk.sum()),patch_km2=None)]+[dict(id=f'A{i+1}',**q) for i,q in enumerate(sites)]
# ---- per-site indicators
NFP=int(AREQ*1e6/(RES*RES))
from rasterio.features import rasterize as _rz
FOOT={}
def footprint(s):
    if s['id']=='Existing':
        m=_rz([(foot.geometry.iloc[0],1)],out_shape=(NY,NX),transform=T,fill=0,dtype='uint8').astype(bool) if len(foot) else None
        return m
    pm=(lab4==lab4[s['r'],s['c']])
    rr_,cc_=np.nonzero(pm); d=np.hypot(rr_-s['r'],cc_-s['c']); o=np.argsort(d)[:NFP]
    m=np.zeros((NY,NX),bool); m[rr_[o],cc_[o]]=True; return m
def sdisk(a,r_,c_,_cur={}):
    return float(np.nanmean(np.where(_cur['m'],a,np.nan)[_cur['bb']]))

popXY=np.c_[XX[pop>0],YY[pop>0]]; popV=pop[pop>0]
veg10w=np.select([vegcls==3,vegcls==2,vegcls==1],[1.0,0.6,0.25],0).astype('float32')
def kvec(sx,sy,tx,ty,f=Fn,calm=CALM):
    dx=tx-sx; dy=ty-sy; d=np.hypot(dx,dy)/1000; frm=((np.degrees(np.arctan2(dx,dy))+360)%360+180)%360
    ang=np.zeros_like(d)
    for k in range(16):
        dd=np.abs(((frm-SECT[k])+180)%360-180); ang+=np.exp(-0.5*(dd/SIG)**2)*f[k]
    ang/=(SIG*math.sqrt(2*math.pi)/22.5); e=((1-calm)*ang+calm/16)*np.exp(-d/LDEC); e[d>RMAX]=0; return e
LAM=60.0
def path_veg(sx,sy,tx,ty,vegmap):
    """effective vegetated path length (m) along straight lines source->targets on 10 m veg weight map"""
    out=np.zeros(len(tx),'float32'); H,Wd=vegmap.shape
    for i0 in range(0,len(tx),2000):
        txx=tx[i0:i0+2000]; tyy=ty[i0:i0+2000]; dd=np.hypot(txx-sx,tyy-sy); ns=np.maximum((dd/10).astype(int),1); nmax=ns.max()
        t=(np.arange(nmax)+.5)[None,:]/ns[:,None]; valid=t<1
        px_=sx+(txx-sx)[:,None]*t; py_=sy+(tyy-sy)[:,None]*t
        cc=((px_-X0)//10).astype(int); rr_=((Y1-py_)//10).astype(int)
        inb=valid&(cc>=0)&(cc<Wd)&(rr_>=0)&(rr_<H)
        v=np.zeros_like(px_,dtype='float32'); v[inb]=vegmap[rr_[inb],cc[inb]]
        out[i0:i0+2000]=v.sum(1)*10*(dd/ (ns*10))
    return out
def site_ind(s,belt=False):
    sx,sy=s['x'],s['y']; e=kvec(sx,sy,popXY[:,0],popXY[:,1]); m=e>0
    vm=veg10w
    if belt:
        vm=veg10w.copy(); r0,c0=int((Y1-sy)//10),int((sx-X0)//10); n=int((rp+250)//10)
        yy_,xx_=np.mgrid[-n:n+1,-n:n+1]; ring=(np.hypot(xx_,yy_)*10>=rp+50)&(np.hypot(xx_,yy_)*10<=rp+250)
        sub=vm[r0-n:r0+n+1,c0-n:c0+n+1]; sub[ring]=np.maximum(sub[ring],1.0)
    pv=path_veg(sx,sy,popXY[m,0],popXY[m,1],vm); inter=1-np.exp(-pv/LAM)
    pe=float((e[m]*popV[m]).sum()); bii=float((e[m]*popV[m]*inter).sum()/pe) if pe>0 else 0
    return pe,bii
for s in allS:
    fm=footprint(s); FOOT[s['id']]=fm; rows_,cols_=np.nonzero(fm); sdisk.__defaults__[0]['m']=fm; sdisk.__defaults__[0]['bb']=(slice(rows_.min(),rows_.max()+1),slice(cols_.min(),cols_.max()+1))
    s['foot_ha']=float(fm.sum()*RES*RES/1e4)
    r_,c_=s['r'],s['c']; s['lon'],s['lat']=[round(v,5) for v in Tf.from_crs(32640,4326,always_xy=True).transform(s['x'],s['y'])]
    s['zone']=None
    dd=np.hypot(popXY[:,0]-s['x'],popXY[:,1]-s['y'])/1000
    s['pop3km']=float(popV[dd<=3].sum()); s['pop5km']=float(popV[dd<=5].sum()); s['pop10km']=float(popV[dd<=10].sum())
    s['PEI'],s['BII']=site_ind(s); _,s['BII_belt']=site_ind(s,belt=True)
    s['PEI_season']={k:float((kvec(s['x'],s['y'],popXY[:,0],popXY[:,1],np.array(v)/np.sum(v))*popV).sum()) for k,v in FS.items()}
    s['d_settle']=float(d_set[r_,c_]); s['d_school']=float(d_sch[r_,c_]); s['d_wadi10']=float(d_w10[r_,c_]); s['hand']=float(hand[r_,c_])
    s['d_protected']=float(d_prot[r_,c_]); s['d_road']=float(d_road[r_,c_]); s['d_power']=float(d_pow[r_,c_]); s['d_limestone']=float(min(d_sed[r_,c_],d_quar[r_,c_]))
    s['d_quarry']=float(d_quar[r_,c_]); s['d_water']=float(d_wat[r_,c_]); s['geo']=int(geo[r_,c_])
    s['slope_mean']=sdisk(slope,r_,c_); s['elev_mean']=sdisk(L['dem'],r_,c_); s['tri_mean']=sdisk(L['tri'],r_,c_)
    s['ndvi_mean']=sdisk(np.nan_to_num(ndvi30),r_,c_); s['evi_mean']=sdisk(np.nan_to_num(evi30),r_,c_)
    s['veg_loss_ha']=float(np.nansum(np.where(fm,np.nan_to_num(veg30),0))*RES*RES/1e4); s['dense_loss_ha']=float(np.nansum(np.where(fm,np.nan_to_num(dense30),0))*RES*RES/1e4)
    s['gwv_mean']=sdisk(gwv,r_,c_); s['excl_frac']=sdisk(excl.astype('float32'),r_,c_)
    s['crit']={k:sdisk(C[k],r_,c_) for k in keys}
    s['S_disk']=float(sum(WF[k]*s['crit'][k] for k in keys))
    s['adequacy']=(s['patch_km2']/AREQ) if s['patch_km2'] else None
    s['zone_id']=int(L['zone_id'][r_,c_])
Z=gpd.read_file('/home/claude/in/src/Dibba_Zone_Boundary.shp')
zn=dict(zip(Z.pkZoneID,Z.NameEn))
for s in allS: s['zone']=zn.get(s['zone_id'],'—')
ex=allS[0]
for s in allS: s['PEI_red_pct']=100*(1-s['PEI']/ex['PEI'])
R['sites']=allS; R['AREQ_km2']=AREQ; R['r_plant_m']=rp
# ================= sensitivity =================
ids=[s['id'] for s in allS[1:]]; Xs=np.array([[s['crit'][k] for k in keys] for s in allS[1:]])
base=Xs@Wv; oat=[]
for j,k in enumerate(keys):
    for dl in (-.2,.2):
        w2=Wv.copy(); w2[j]*=1+dl; w2/=w2.sum(); sc=Xs@w2; oat.append(dict(c=k,d=dl,top=ids[int(np.argmax(sc))],rank=[ids[i] for i in np.argsort(-sc)]))
rng=np.random.default_rng(7); MC=np.zeros((len(ids),len(ids)))
for _ in range(5000):
    w2=rng.dirichlet(Wv*150); o=np.argsort(-(Xs@w2))
    for pos,i in enumerate(o): MC[i,pos]+=1
MC/=5000
# map stability (class 5 Jaccard) on feasible cells
fv=CS[:,feas]; base5=(fv.T@Wv)>=BR[3]; jac=[]
for j in range(len(keys)):
    for dl in (-.2,.2):
        w2=Wv.copy(); w2[j]*=1+dl; w2/=w2.sum(); b2=(fv.T@w2)>=BR[3]; jac.append(float((base5&b2).sum()/max(1,(base5|b2).sum())))
# equal-weights and initial-weights alternatives
R['sens']=dict(oat=oat,mc=MC.tolist(),top_freq={i:float(MC[n,0]) for n,i in enumerate(ids)},jac_min=min(jac),jac_mean=float(np.mean(jac)),
    rank_equal=[ids[i] for i in np.argsort(-(Xs@np.full(len(keys),1/len(keys))))],rank_init=[ids[i] for i in np.argsort(-(Xs@np.array([INIT[k]/100 for k in keys])))],
    base_scores=dict(zip(ids,base.tolist())))
# ================= vegetation summary =================
st=study
R['veg']=dict(ndvi_mean=float(np.nanmean(ndvi30[st])),evi_mean=float(np.nanmean(evi30[st])),
   cls_km2={int(c):float(((vegcls[:NY*3,:NX*3]==c)&np.repeat(np.repeat(study,3,0),3,1)).sum()*100/1e6) for c in range(4)},
   n_belts=int(len(B)),n_effective=int(B.effective.sum()),eff_area_ha=float(B[B.effective].area_ha.sum()),
   width_median=float(B.width_mean_m.median()),eff_width_median=float(B[B.effective].width_mean_m.median()) if B.effective.any() else None,
   dates=json.load(open(f'{RAW}/s2_now_dates.json')))
B.to_csv(f'{O}/vegetation_belts.csv',index=False)
# ================= exposure of existing plant + hex risk =================
ki=kgrid(30,rmax=RMAX); n=ki.shape[0]//2
E=np.zeros((NY,NX),'float32'); r0,c0=pr,pc
ys0,ye0=max(0,r0-n),min(NY,r0+n+1); xs0,xe0=max(0,c0-n),min(NX,c0+n+1)
E[ys0:ye0,xs0:xe0]=ki[n-(r0-ys0):n+(ye0-r0),n-(c0-xs0):n+(xe0-c0)]
E=E/E.max()*100
# ---- save grids
np.savez_compressed(f'{O}/results_grids.npz',S=S.astype('float32'),Scls=Scls.astype('int8'),excl=excl,excl_s1=excl_s1,Scls_s1=Scls_s1.astype('int8'),lab4=lab4.astype('int32'),E=E,PEI=PEI.astype('float32'),
    ndvi30=ndvi30,evi30=evi30,veg30=veg30,VB=VB.astype('float32'),geo=geo.astype('int8'),**{k:C[k].astype('float32') for k in keys},
    d_set=d_set.astype('float32'),gwv=gwv.astype('float32'),P5=P5.astype('float32'))
np.savez_compressed(f'{O}/footprints.npz',**{k:v for k,v in FOOT.items() if v is not None}); np.save(f'{O}/vegcls10.npy',vegcls); np.save(f'{O}/ndvi10.npy',ndvi)
json.dump(R,open(f'{O}/results.json','w'),indent=1,default=float)
print(json.dumps({k:R[k] for k in ['exclusion_km2','suit_km2','plant_footprint_ha','veg']},indent=0,default=float))
print('AHP group CR',AHP['groups']['CR'],{g:round(v['CR'],4) for g,v in AHP['local'].items()})
for s in allS: print(s['id'],s['zone'],round(s['S_disk'],3),s['patch_km2'],round(s['pop5km']),round(s['PEI']),round(s['PEI_red_pct'],1),round(s['BII'],3),round(s['BII_belt'],3),round(s['veg_loss_ha'],1),round(s['d_limestone'],2),round(s['d_road'],2),round(s['slope_mean'],1))
print(R['sens']['top_freq'],R['sens']['rank_equal'],R['sens']['rank_init'],R['sens']['jac_mean'])
