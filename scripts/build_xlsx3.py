import json, openpyxl, shutil
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.formatting.rule import CellIsRule, FormulaRule
from openpyxl.comments import Comment
W='/home/claude/work'; SRC=f'{W}/deliver2/AHP_Suitability_RiskRegister_Dibba.xlsx'; OUT=f'{W}/deliver3/AHP_Criteria_RiskMatrix_Dibba.xlsx'
shutil.copy(SRC,OUT); wb=openpyxl.load_workbook(OUT)
R=json.load(open(f'{W}/out2/results.json')); RG=json.load(open(f'{W}/outR/regional_z35.json')); DD=json.load(open(f'{W}/outR/dibba_dustfree.json'))
C3=json.load(open(f'{W}/outR/case3.json')); PM=json.load(open(f'{W}/outR/permanent.json')); FU=json.load(open(f'{W}/outR/future.json'))
HF=PatternFill('solid',fgColor='2E9D3A'); HFONT=Font(bold=True,color='FFFFFF'); BLUE=Font(color='0000FF'); GRN=Font(color='008000'); B=Font(bold=True)
thin=Side(style='thin',color='BFBFBF'); BOX=Border(top=thin,bottom=thin,left=thin,right=thin)
RISKF={'Low':'2E9D3A','Medium':'F6C500','High':'F39021','Very high':'E0301E'}
def header(ws,row,vals,col=1):
    for i,v in enumerate(vals):
        c=ws.cell(row,col+i,v); c.fill=HF; c.font=HFONT; c.alignment=Alignment(wrap_text=True,vertical='center'); c.border=BOX
def widths(ws,ws_):
    for k,v in ws_.items(): ws.column_dimensions[k].width=v
def title(ws,t,sub=None):
    ws['A1']=t; ws['A1'].font=Font(bold=True,size=13)
    if sub: ws['A2']=sub; ws['A2'].font=Font(italic=True,color='7A8087')

# ---------------- Criteria ----------------
ws=wb.create_sheet('Criteria',1); title(ws,'Criteria definitions, standardisation and weights','Initial weights link to sheet Initial weights; AHP weights link to sheet Final weights (green text = links).')
resc={'C1':'distance 1 → 6 km','C2':'residents ≤ 5 km, max → 0','C3':'distance 2 → 8 km','C4':'PEI potential, P95 → P5','C5':'1 − NDVI (600 m), 0.30 → 0.06','C6':'veg. fraction in wind ring 0.3–3 km',
      'C7':'bare 1.0 … crops 0.1, built/water 0','C8':'min(wadi 0.2→1.5 km, HAND 2→15 m)','C9':'1 − (low HAND × low slope)','C10':'dist. to carbonate/quarry 12 → 0 km','C11':'carbonate 1.0, Quaternary 0.7, ophiolite 0.5',
      'C12':'road 6 → 0.3 km','C13':'power 6 → 0.3 km','C14':'rail 40 → 5 km','C15':'water infrastructure 8 → 0.5 km','C16':'slope 15 → 2 %','C17':'elevation 500 → 30 m','C18':'TRI 15 → 2 m'}
src={'C1':'Overture buildings + WorldPop','C2':'WorldPop 2020','C3':'Overture places (schools, health)','C4':'ERA5 2015–2024 + WorldPop','C5':'Sentinel-2 L2A 2025','C6':'Sentinel-2 L2A 2025','C7':'ESA WorldCover 2021 + Overture land use',
     'C8':'Copernicus GLO-30 (flow, HAND)','C9':'Copernicus GLO-30','C10':'Macrostrat + Overture quarries','C11':'Macrostrat lithology','C12':'Overture roads','C13':'Overture power','C14':'Overture rail','C15':'Overture water infrastructure',
     'C16':'Copernicus GLO-30','C17':'Copernicus GLO-30','C18':'Copernicus GLO-30 (Riley 1999)'}
header(ws,4,['Group','Code','Criterion','Data source','Rescaling to 0–1 (worst → best)','Initial weight','AHP global weight','Change (AHP − initial)','Rank (AHP)'])
r=5
for g,cs in R['groups'].items():
    for c in cs:
        fr=3+list(R['criteria']).index(c)-1  # Final weights row: header row 1, data from 2
        fr=[i for i in range(2,20) if wb['Final weights'].cell(i,2).value==c][0]
        ir=[i for i in range(2,20) if wb['Initial weights'].cell(i,2).value==c][0]
        ws.cell(r,1,g); ws.cell(r,2,c); ws.cell(r,3,R['criteria'][c]); ws.cell(r,4,src[c]); ws.cell(r,5,resc[c])
        ws.cell(r,6,f"='Initial weights'!D{ir}/100").font=GRN; ws.cell(r,7,f"='Final weights'!F{fr}").font=GRN
        ws.cell(r,8,f'=G{r}-F{r}'); ws.cell(r,9,f'=RANK(G{r},$G$5:$G$22)')
        for k in (6,7,8): ws.cell(r,k).number_format='0.0%'
        for k in range(1,10): ws.cell(r,k).border=BOX
        r+=1
ws.cell(r,5,'Total').font=B; ws.cell(r,6,'=SUM(F5:F22)').number_format='0.0%'; ws.cell(r,7,'=SUM(G5:G22)').number_format='0.0%'
ws.conditional_formatting.add('G5:G22',openpyxl.formatting.rule.ColorScaleRule(start_type='min',start_color='FFFFFF',end_type='max',end_color='8CC43F'))
widths(ws,{'A':26,'B':6,'C':34,'D':34,'E':36,'F':12,'G':14,'H':14,'I':10})

# ---------------- Exclusion ----------------
ws=wb.create_sheet('Exclusion mask'); title(ws,'Area excluded by each constraint (km²)','Values from the 30-m raster analysis (a2_analysis.py). Categories overlap, so they are not additive.')
header(ws,4,['Constraint','S1 strict (km²)','S2 planning (km²)','S1 share of study area','S2 share of study area'])
s1=R['scen']['S1 Strict']; s2=R['scen']['S2 Planning (mitigated)']; k1=list(s1['excl_km2']); k2=list(s2['excl_km2']); r=5
for a,b in zip(k1,k2):
    ws.cell(r,1,a.split('(')[0].strip() if 'Flood' not in a else 'Flood zones'); ws.cell(r,2,round(s1['excl_km2'][a],2)).font=BLUE; ws.cell(r,3,round(s2['excl_km2'][b],2)).font=BLUE
    ws.cell(r,4,f'=B{r}/$B$16'); ws.cell(r,5,f'=C{r}/$B$16')
    for k in (4,5): ws.cell(r,k).number_format='0.0%'
    r+=1
ws.cell(14,1,'Total excluded (union)').font=B; ws.cell(14,2,round(s1['excluded_total'],2)).font=BLUE; ws.cell(14,3,round(s2['excluded_total'],2)).font=BLUE
ws.cell(15,1,'Feasible land').font=B; ws.cell(15,2,'=B16-B14'); ws.cell(15,3,'=B16-C14')
ws.cell(16,1,'Study area'); ws.cell(16,2,round(R['study_km2'],2)).font=BLUE
ws.cell(17,1,'Check: feasible from analysis'); ws.cell(17,2,round(s1['feasible_km2'],2)).font=BLUE; ws.cell(17,3,round(s2['feasible_km2'],2)).font=BLUE
ws['A18']='Blue = values computed in Python (union areas cannot be recomputed from the overlapping categories).'; ws['A18'].font=Font(italic=True,color='7A8087')
widths(ws,{'A':46,'B':16,'C':16,'D':18,'E':18})

# ---------------- Hex risk matrix ----------------
ws=wb.create_sheet('Hex risk matrix'); title(ws,'5 × 5 hexagon risk matrix (400-m hexagons)','Likelihood = wind-weighted exposure class 1–5; severity = population/receptor class 1–5. Counts and residents from a2_hex.py (blue).')
lab=['1','2','3','4','5']
ws['A4']='Hexagon counts'; ws['A4'].font=B
header(ws,5,['Likelihood ↓ / Severity →']+[f'S{s}' for s in lab]+['Total'])
M=R['hex']['risk_matrix']; P=R['hex']['risk_pop']
for i in range(5):
    rr=6+i; ws.cell(rr,1,f'L{5-i}').font=B
    for j in range(5): c=ws.cell(rr,2+j,M[4-i][j]); c.font=BLUE; c.border=BOX
    ws.cell(rr,7,f'=SUM(B{rr}:F{rr})')
ws.cell(11,1,'Total').font=B
for j in range(6): col=openpyxl.utils.get_column_letter(2+j); ws.cell(11,2+j,f'=SUM({col}6:{col}10)')
ws['A13']='Residents (WorldPop 2020)'; ws['A13'].font=B
header(ws,14,['Likelihood ↓ / Severity →']+[f'S{s}' for s in lab]+['Total'])
for i in range(5):
    rr=15+i; ws.cell(rr,1,f'L{5-i}').font=B
    for j in range(5): c=ws.cell(rr,2+j,round(P[4-i][j])); c.font=BLUE; c.number_format='#,##0'; c.border=BOX
    ws.cell(rr,7,f'=SUM(B{rr}:F{rr})').number_format='#,##0'
ws.cell(20,1,'Total').font=B
for j in range(6): col=openpyxl.utils.get_column_letter(2+j); c=ws.cell(20,2+j,f'=SUM({col}15:{col}19)'); c.number_format='#,##0'
ws['A22']='Risk score (L × S)'; ws['A22'].font=B
header(ws,23,['Likelihood ↓ / Severity →']+[f'S{s}' for s in lab])
for i in range(5):
    rr=24+i; ws.cell(rr,1,5-i).font=B
    for j in range(5): c=ws.cell(rr,2+j,f'=$A{rr}*{j+1}'); c.border=BOX; c.alignment=Alignment(horizontal='center')
rng='B24:F28'
for lo,hi,col in [(1,4,'2E9D3A'),(5,9,'F6C500'),(10,14,'F39021'),(15,25,'E0301E')]:
    for area in (rng,'B6:F10','B15:F19'):
        if area==rng: ws.conditional_formatting.add(area,CellIsRule(operator='between',formula=[str(lo),str(hi)],fill=PatternFill('solid',fgColor=col)))
        else:
            tl=area.split(':')[0]; rowoff={'B6':6,'B15':15}[tl]
            ws.conditional_formatting.add(area,FormulaRule(formula=[f'AND((6-(ROW()-{rowoff}+1))*(COLUMN()-1)>={lo},(6-(ROW()-{rowoff}+1))*(COLUMN()-1)<={hi})'],fill=PatternFill('solid',fgColor=col)))
ws['A30']='Summary by risk category'; ws['A30'].font=B
header(ws,31,['Category','Score range','Hexagons','Residents','Share of residents'])
for k,(cat,lo,hi) in enumerate([('Low',1,4),('Medium',5,9),('High',10,14),('Very high',15,25)]):
    rr=32+k; ws.cell(rr,1,cat).fill=PatternFill('solid',fgColor=RISKF[cat]); ws.cell(rr,2,f'{lo}–{hi}')
    ws.cell(rr,3,f'=SUMPRODUCT((B24:F28>={lo})*(B24:F28<={hi})*B6:F10)'); ws.cell(rr,4,f'=SUMPRODUCT((B24:F28>={lo})*(B24:F28<={hi})*B15:F19)').number_format='#,##0'
    ws.cell(rr,5,f'=D{rr}/$G$20').number_format='0.0%'
ws.cell(36,1,'Total').font=B; ws.cell(36,3,'=SUM(C32:C35)'); ws.cell(36,4,'=SUM(D32:D35)').number_format='#,##0'
ws['A37']='Hexagons with zero exposure or zero population fall outside the matrix; totals therefore cover only matrix cells.'; ws['A37'].font=Font(italic=True,color='7A8087')
widths(ws,{'A':26,'B':12,'C':12,'D':12,'E':14,'F':12,'G':12})

# ---------------- Register matrix ----------------
ws=wb.create_sheet('Register matrix'); title(ws,'Project risk register on 5 × 5 matrices','Counts of risks R1–R10 per cell, linked live to sheet Risk register (edit L and S there).')
for blk,(lc,sc,name) in enumerate([('C','D','Status quo (existing plant)'),('G','H','Relocation to A1')]):
    c0=1+blk*8; ws.cell(4,c0,name).font=B
    header(ws,5,['L ↓ / S →']+[f'S{j}' for j in range(1,6)],c0)
    for i in range(5):
        L=5-i; rr=6+i; ws.cell(rr,c0,f'L{L}').font=B
        for j in range(5):
            cc=ws.cell(rr,c0+1+j,f"=COUNTIFS('Risk register'!${lc}$2:${lc}$11,{L},'Risk register'!${sc}$2:${sc}$11,{j+1})"); cc.alignment=Alignment(horizontal='center'); cc.border=BOX
            s=L*(j+1); col='2E9D3A' if s<=4 else 'F6C500' if s<=9 else 'F39021' if s<=14 else 'E0301E'
            cc.fill=PatternFill('solid',fgColor=col)
    ws.cell(12,c0,'Mean score'); ws.cell(12,c0+1,f"=AVERAGE('Risk register'!{'E' if blk==0 else 'I'}2:{'E' if blk==0 else 'I'}11)").number_format='0.0'
header(ws,14,['ID','Risk','Status quo','Rating','A1','Rating','Change'])
for i in range(10):
    rr=15+i; s=2+i
    ws.cell(rr,1,f"='Risk register'!A{s}").font=GRN; ws.cell(rr,2,f"='Risk register'!B{s}").font=GRN
    ws.cell(rr,3,f"='Risk register'!E{s}").font=GRN; ws.cell(rr,4,f"='Risk register'!F{s}").font=GRN
    ws.cell(rr,5,f"='Risk register'!I{s}").font=GRN; ws.cell(rr,6,f"='Risk register'!J{s}").font=GRN; ws.cell(rr,7,f'=E{rr}-C{rr}')
ws['A26']='Cell colours: green Low (1–4), yellow Medium (5–9), orange High (10–14), red Very high (15–25). Ratings are expert judgement (ISO 31000).'; ws['A26'].font=Font(italic=True,color='7A8087')
widths(ws,{'A':10,'B':44,'C':11,'D':11,'E':11,'F':11,'G':11,'I':10})

# ---------------- Decision cases ----------------
ws=wb.create_sheet('Decision cases'); title(ws,'Dust-reach test: three relocation cases and the permanent site','Dust zone = 3 km all round + 5 km downwind in ERA5 sectors ≥ 10 % of hours. Residents: WorldPop 2020 (blue = model outputs).')
ws['A4']='Existing plant: residents in dust zone'; ws['B4']=round(DD['existing_res_c']); ws['B4'].font=BLUE; ws['B4'].number_format='#,##0'
ws['A6']='Case 1 — regional search, zero residents in dust zone'; ws['A6'].font=B
header(ws,7,['Site','Emirate','Lon','Lat','S','Patch (km²)','Slope (%)','Elevation (m)','To settlement (km)','To road (km)','To rail (km)','From plant (km)','Residents in zone'])
em=lambda q:'Ras Al Khaimah' if 'رأس' in q['emirate'] else 'Sharjah'
for k,q in enumerate(RG['candidates']):
    rr=8+k; vals=[q['id'],em(q),q['lon'],q['lat'],round(q['S'],3),round(q['patch_km2'],2),round(q['slope'],1),round(q['elev']),round(q['d_settle'],2),round(q['d_road'],2),round(q['d_rail'],1),round(q['dist_from_plant_km'],1),0]
    for j,v in enumerate(vals): c=ws.cell(rr,1+j,v); c.border=BOX; c.font=BLUE if j>=2 else Font()
ws['A14']='Case 2 — inside the Dibba boundary, fewest residents reached'; ws['A14'].font=B
header(ws,15,['Site','Zone','Lon','Lat','Residents (centre)','Residents (worst point)','Reduction vs existing','S','Slope (%)','From plant (km)'])
for k,q in enumerate(DD['candidates']):
    rr=16+k; vals=[q['id'],q['zone'].title(),q['lon'],q['lat'],round(q['res_c']),round(q['residents_reached_max']),f'=1-E{rr}/$B$4',round(q['S'],3),round(q['slope'],1),round(q['dist_plant_km'],1)]
    for j,v in enumerate(vals): c=ws.cell(rr,1+j,v); c.border=BOX; c.font=BLUE if j in (2,3,4,5,7,8,9) else Font()
    ws.cell(rr,7).number_format='0%'; ws.cell(rr,5).number_format='#,##0'; ws.cell(rr,6).number_format='#,##0'
ws['A22']='Case 3 — adjacent site A2'; ws['A22'].font=B
header(ws,23,['Site','Residents in dust zone','Change vs existing','Shared with existing zone','Share shared'])
for k,(n,v) in enumerate([('Existing',C3['existing']),('A2',C3['A2']),('A1',C3['A1'])]):
    rr=24+k; ws.cell(rr,1,n); ws.cell(rr,2,round(v)).font=BLUE; ws.cell(rr,2).number_format='#,##0'; ws.cell(rr,3,f'=B{rr}/$B$24-1').number_format='+0%;-0%;0%'
ws.cell(25,4,round(C3['shared_E_A2'])).font=BLUE; ws.cell(25,5,'=D25/B25').number_format='0%'
ws['A28']='Permanent site P1 — growth and strict tests'; ws['A28'].font=B
header(ws,29,['Test','Dust-free buildable land in region (km²)','P1 passes?'])
tests=[('T1 today, 3 km + 5 km','T1 now, 3+5 km','T1'),('T2 today, 3 km + 7 km','T2 now, 3+7 km','T2'),('T3 settlements +1 km, 3 km + 5 km','T3 grown +1 km, 3+5 km','T3'),('T4 settlements +1 km, 3 km + 7 km','T4 grown +1 km, 3+7 km',None)]
for k,(a,b,t) in enumerate(tests):
    rr=30+k; ws.cell(rr,1,a); ws.cell(rr,2,round(FU['tests_km2'][b],1)).font=BLUE; ws.cell(rr,3,('Yes' if PM['tests'][t] else 'No') if t else 'No (no patch ≥ 3.6 km²)')
ws['A35']='P1 location'; ws['B35']=f"{PM['lat']:.4f} N, {PM['lon']:.4f} E"
for k,(a,v) in enumerate([('Robust dust-free patch (km²)',PM['core_km2']),('Plant footprint (km²)',1.2),('Expansion reserve (km²)',PM['reserve_km2']),('Nearest settlement (km)',PM['d_settle_km']),('Railway (km)',PM['d_rail_km']),('Main road (km)',PM['d_road_km']),('From existing plant (km)',PM['dist_plant_km']),('Residents with 7-km downwind arm',PM['res_zone7'])]):
    ws.cell(36+k,1,a); c=ws.cell(36+k,2,round(v,2)); c.font=BLUE
widths(ws,{'A':40,'B':20,'C':14,'D':14,'E':14,'F':16,'G':16,'H':14,'I':16,'J':14,'K':12,'L':14,'M':16})

# ---------------- README ----------------
ws=wb.create_sheet('README',0); title(ws,'Dibba cement plant relocation — AHP, criteria and risk workbook','Companion to: Geospatial multi-criteria siting for relocating a cement plant (Alkamel et al.)')
rows=[('Sheet','Content'),('Criteria','18 criteria: data source, 0–1 rescaling, initial vs AHP weights, rank'),('Initial weights','Initial weights (%) set by the authors; total 100 % (blue = editable)'),
      ('AHP groups','8 × 8 Saaty matrix of the groups; eigenvector, λmax, CI, CR'),('AHP local','Local matrices within each group with CR'),('Final weights','Global weight = group × local weight; Python check column'),
      ('Site ranking','Alternative sites A1–A3 scores'),('Sensitivity','One-at-a-time ±20 % and Monte Carlo results'),('Exclusion mask','Area excluded by each constraint, scenarios S1 and S2'),
      ('Hex risk matrix','5 × 5 hexagon risk matrix (counts, residents, scores, categories)'),('Risk register','R1–R10 likelihood × severity for status quo and relocation to A1 (blue = editable)'),
      ('Register matrix','Risk register placed on 5 × 5 matrices; updates when the register changes'),('Decision cases','Case 1 regional, Case 2 inside Dibba, Case 3 A2, permanent site P1'),
      ('',''),('Colour code','Blue text = input or model output (edit or replace); black = formula; green = link to another sheet; header fill green')]
for k,(a,b) in enumerate(rows):
    ws.cell(4+k,1,a); ws.cell(4+k,2,b)
    if k==0: header(ws,4,['Sheet','Content'])
widths(ws,{'A':22,'B':95})
wb.move_sheet('Criteria',offset=-(wb.sheetnames.index('Criteria')-1))
wb.save(OUT); print(wb.sheetnames)
