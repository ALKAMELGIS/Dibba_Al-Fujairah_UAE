import json
R=json.load(open('/home/claude/work/out2/results.json')); ex=R['sites'][0]; rec=sorted(R['sites'][1:],key=lambda s:-s['PEI_red_pct'])[0]
RR=[('R1','Dust deposition in Dibba town (westerly regime)',(4,5),(1,4),f"ERA5: W 20 % of hours; {ex['pop5km']:,.0f} residents ≤ 5 km (WorldPop)"),
 ('R2','Kiln upset / filter-failure emission episodes',(3,4),(3,2),'Two kilns, 4.0 Mt/yr; fewer receptors downwind after relocation'),
 ('R3','Urban encroachment toward the plant',(4,4),(2,2),f"{R.get('urban_change',{}).get('hist_ha',[0,0,0])[1]+R.get('urban_change',{}).get('hist_ha',[0,0,0])[2]:.0f} ha new built-up 2–6 km from plant (Sentinel-2)"),
 ('R4','Exposure of schools and hospitals',(3,5),(1,3),f"Nearest receptor {ex['d_school']:.1f} km from plant vs {rec['d_school']:.1f} km at {rec['id']}"),
 ('R5','Haul-traffic dust through settlements',(4,3),(3,3),f"{rec['id']}: {rec['d_limestone']:.1f} km to limestone, {rec['d_road']:.1f} km to main road"),
 ('R6','Loss of vegetation / wadi ecology',(2,2),(2,3),f"Vegetation lost {rec['veg_loss_ha']:.1f} ha; {rec['d_protected']:.1f} km to Wadi Wurayah zone"),
 ('R7','Flash flood and groundwater contamination',(2,3),(2,3),f"HAND {rec['hand']:.0f} m, {rec['d_wadi10']:.1f} km to major wadi"),
 ('R8','Relocation capital cost / stranded assets',(1,1),(5,4),'Plant since 1979; phased relocation needed'),
 ('R9','Earthworks on rugged terrain',(1,1),(3,3),f"Footprint slope {rec['slope_mean']:.1f} %, TRI {rec['tri_mean']:.1f} m"),
 ('R10','Data and model uncertainty',(3,3),(3,3),'ERA5 0.25° winds, WorldPop 2020, coarse geology; screening kernel')]
def rt(s): return 'Low' if s<=4 else 'Medium' if s<=9 else 'High' if s<=14 else 'Very high'
out=[dict(id=a,site=rec['id'],risk=b,sq_L=c[0],sq_I=c[1],sq_S=c[0]*c[1],sq_R=rt(c[0]*c[1]),rl_L=d[0],rl_I=d[1],rl_S=d[0]*d[1],rl_R=rt(d[0]*d[1]),evidence=e) for a,b,c,d,e in RR]
json.dump(out,open('/home/claude/work/out2/risk_register.json','w'),indent=1); print(rec['id'],[ (o['id'],o['sq_S'],o['rl_S']) for o in out])
