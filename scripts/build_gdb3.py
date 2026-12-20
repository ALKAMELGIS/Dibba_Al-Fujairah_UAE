"""Complete, ordered GDB (vectors in thematic feature datasets + catalog tables) and thematic raster folders."""
import os, shutil, json, pyogrio, geopandas as gpd, pandas as pd, rasterio
W='/home/claude/work'; SRC=f'{W}/deliver2/Dibba_CementRelocation.gdb'; D3=f'{W}/deliver3'; G=f'{D3}/Dibba_CementRelocation.gdb'
shutil.rmtree(G, ignore_errors=True)
FDS={'FD01_Boundaries':['StudyArea','Zones','Countries','Protected_Area'],
     'FD02_Infrastructure':['CementPlant_Existing','Industrial_Quarry_LandUse','Roads_Main','Power_Point','Power_LineString','Power_Polygon','Water_Infrastructure_Point','Water_Infrastructure_LineString','Water_Infrastructure_Polygon'],
     'FD03_Receptors':['Settlements','Schools_Hospitals','Buildings_Overture'],
     'FD04_Environment':['Wadis_Major','Farms_Orchards','Vegetation_Belts_pts'],
     'FD05_Analysis':['Hex_Analysis_400m','Exclusion_Mask_S2','Suitability_Classes'],
     'FD06_Alternative_Sites':['Candidate_Sites','Site_Footprints','Proposed_GreenBelts'],
     'FD07_Decision_Cases':['Case1_Regional_Candidates','Case1_Regional_Footprints','Case2_Dibba_MinReach_Candidates','Case3_DustZones','Permanent_Site_P1','Permanent_DustFree_Robust']}
TABLES=['AHP_Weights','ERA5_WindRose','Risk_Register']
names=[l[0] for l in pyogrio.list_layers(SRC)]; done=[]
for fd,lst in FDS.items():
    for n in lst:
        g=pyogrio.read_dataframe(SRC,layer=n)
        if g.crs is None or g.crs.to_epsg()!=32640: g=g.to_crs(32640)
        g.to_file(G,layer=n,driver='OpenFileGDB',FEATURE_DATASET=fd,promote_to_multi=True); done.append(n)
for t in TABLES:
    df=pyogrio.read_dataframe(SRC,layer=t,read_geometry=False); gpd.GeoDataFrame(df).to_file(G,layer=t,driver='OpenFileGDB'); done.append(t)
missing=set(names)-set(done); print('missing', missing)
# extra tables
R=json.load(open(f'{W}/out2/results.json'))
crit=pd.DataFrame([dict(Code=c,Criterion=R['criteria'][c],Group=g,Initial_weight=R['ahp']['init'][c],AHP_weight=R['ahp']['final'][c]) for g,cs in R['groups'].items() for c in cs])
gpd.GeoDataFrame(crit).to_file(G,layer='Criteria_Weights',driver='OpenFileGDB')
# rasters into thematic folders
RS=f'{W}/deliver2/Rasters'; RD=f'{D3}/Rasters'; shutil.rmtree(RD,ignore_errors=True)
theme={'DEM':'01_Terrain','Slope_pct':'01_Terrain','TRI':'01_Terrain','FlowAcc_km2':'01_Terrain','HAND':'01_Terrain',
       'NDVI':'02_Vegetation','EVI':'02_Vegetation','VegBuffer_potential':'02_Vegetation','WorldCover':'03_LandCover_Population','Population_WorldPop':'03_LandCover_Population',
       'PEI_potential':'04_Exposure','Exposure_Existing':'04_Exposure','Exclusion_S2':'06_Suitability','Suitability_S':'06_Suitability','Suitability_Class':'06_Suitability',
       'Regional_ResidentsInDustZone_60m':'07_Decision_Cases','Regional_DustFree_Feasible_0none_1now_2growth':'07_Decision_Cases'}
rows=[]
for f in sorted(os.listdir(RS)):
    if not f.endswith('.tif'): continue
    n=f[:-4]; th=theme.get(n,'05_Criteria_0to1' if n.startswith('Crit_') else '99_Other'); os.makedirs(f'{RD}/{th}',exist_ok=True)
    shutil.copy(f'{RS}/{f}',f'{RD}/{th}/{f}')
    with rasterio.open(f'{RS}/{f}') as r: rows.append(dict(Raster=n,Theme=th,Path=f'Rasters/{th}/{f}',Cell_m=round(r.res[0],1),Rows=r.height,Cols=r.width,DType=r.dtypes[0],EPSG=r.crs.to_epsg()))
cat=pd.DataFrame(rows); gpd.GeoDataFrame(cat).to_file(G,layer='Raster_Catalog',driver='OpenFileGDB'); cat.to_csv(f'{RD}/Raster_Catalog.csv',index=False)
print(len(done)+2,'layers/tables;',len(rows),'rasters'); print(cat.groupby('Theme').size())
