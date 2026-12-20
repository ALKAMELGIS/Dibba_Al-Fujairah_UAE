# Moving a cement plant away from its dust · Dibba Al Fujairah, UAE

**Spatial Decision Intelligence for Industrial Relocation: Assessing Environmental Exposure and Site Suitability for Cement Plant Siting in Dibba Al Fujairah, UAE**
Mohamed A. Alkamel, Hassan Salem Al Yamahi, Awatf Al Dhanhani, Amna Al Kaabi, Mona Alyamahi, Saeed Alyamahi, Ahmed Ali, Roaa Gamar, Rami Abdullah, Huda Al Suraidi, Maryam Al Dhanhani

Mohamed A. Alkamel (Independent Researcher, Abu Dhabi; corresponding author) · Dibba Municipality · Parsons Corporation

The Ghob cement plant has operated on the edge of Dibba since 1979, and **2,900** residents now live inside its dust zone (3 km all round, 5 km downwind). No buildable land inside Dibba keeps every home out of the zone; the best site, on the Al Busseira plain, cuts the residents reached to **157 (−95%)**. The adjacent site A2 leaves **98%** of the same residents downwind. A permanent site **35 km inland** in Ras Al Khaimah keeps every home dust-free, even after 1 km of settlement growth.

| Page | What it is |
|---|---|
| [`/`](index.html) | Landing page |
| [`/story/`](story/) | A guided story in fourteen steps (English and Arabic) |
| [`/web/`](web/) | Interactive map: layers (dust reach, exposure, suitability, risk, population) and a site selector that redraws the dust zone and counts the residents inside it |
| [`/data/`](data/) | GIS layers (GeoJSON), CSV tables, AHP and risk workbook, Earth Engine scripts, ArcGIS Pro toolbox |
| [`/paper/`](paper/) | Abstract, graphical abstract, decision cases, key maps, citation |

Add `?lang=ar` to any page for Arabic.

## Method in brief
- Open data on a 30-m grid (UTM 40N): Copernicus GLO-30, Sentinel-2 L2A 2025, ESA WorldCover 2021, WorldPop 2020, ERA5 hourly winds 2015–2024, Overture Maps 2026-12.
- Wind-weighted exposure index and a 5 × 5 risk matrix on 400-m hexagons.
- Eighteen criteria in eight groups, hierarchical AHP (group CR = 0.0097), exclusion mask (strict and planning), weighted overlay, site location for a 1.2 km² plant, ±20 % and 5,000 Monte Carlo sensitivity runs.
- Dust-reach test (3 km all round + 5 km downwind in ERA5 sectors ≥ 10 % of hours) inside Dibba and over 5,187 km² of UAE land, and a settlement-growth test for a permanent site.

## Run locally
```
python -m http.server 8000   # then open http://localhost:8000
```
The site is static (d3 7.8.5 from cdnjs). `scripts/build_site_data.py` rebuilds `data/dibba.json` from the analysis outputs (set `WORK` to the analysis folder).

## Limits
The dust zone is a screening rule, not a dispersion model; ERA5 (0.25°) cannot resolve wadi channelling; WorldPop 2020 under-counts the 2025 population. Field dust-fall measurements are needed before any decision. Municipal zone boundaries are not redistributed.

## Licence and citation
Data and figures: CC BY 4.0. Code: MIT (see `LICENSE`). Cite as in `CITATION.cff`. The manuscript is in preparation.
