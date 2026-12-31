# US quarterly New Keynesian panel

| File | Rows excluding header | Columns | Coverage | SHA-256 (raw bytes) |
|---|---:|---:|---|---|
| us_nk_dsge.csv | 171 | 8 | 1984Q1–2026Q3 | `951a25cda54b7a5bf54f2d407bffd4f90b0b495268ad9687862fed376be9c6bb` |

Byte-for-byte copy of `/tmp/sota-data/us_nk_dsge.csv`, staged snapshot dated 2026-12-25 (host file modification time 18:40:35 Eastern). No ALFRED release timestamp or revision history was supplied. The checksum identifies the exact vintage used here.

Series identifiers link to FRED at the Federal Reserve Bank of St. Louis.
[GDPC1](https://fred.stlouisfed.org/series/GDPC1) and [GDPDEF](https://fred.stlouisfed.org/series/GDPDEF) are BEA real GDP and implicit GDP deflator. [FEDFUNDS](https://fred.stlouisfed.org/series/FEDFUNDS) is the effective federal funds rate (quarterly mean of monthly annual percentages). The panel also supplies a period index, quarter, output gap proxy x, centered quarterly inflation pi and centered quarterly rate r. These transforms are supplied columns, with no real-time interpretation. For the observation equation we use x/100, pi/100 and (FEDFUNDS − 4)/400 in decimal quarterly units. The rate uses the model steady state. No imputation or winsorization.
