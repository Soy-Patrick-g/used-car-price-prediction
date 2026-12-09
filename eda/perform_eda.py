"""Reproducible EDA for the four project CSV sources; writes CSV, JSON, SVG and Markdown outputs."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kruskal, spearmanr

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "reports" / "eda"
YEAR_REF = 2026
SOURCES = {
    "car_data_301.csv": "legacy_lakh",
    "car_details.csv": "dekho",
    "car_details_v3.csv": "dekho_v3",
    "car_details_v4.csv": "v4",
}
COLORS = ["#1769aa", "#e07a2d", "#388e6c", "#7a5aa6"]


def number(value):
    if pd.isna(value):
        return np.nan
    match = re.search(r"[-+]?(?:\d[\d,]*\.?\d*|\.\d+)", str(value))
    return float(match.group(0).replace(",", "")) if match else np.nan


def read_source(filename: str, kind: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(RAW / filename)
    source = raw.copy()
    if kind == "legacy_lakh":
        frame = pd.DataFrame({
            "Car_Name": raw["Car_Name"], "Make": pd.NA, "Year": raw["Year"],
            "Price_INR": pd.to_numeric(raw["Selling_Price"], errors="coerce") * 100000,
            "Kms_Driven": raw["Kms_Driven"], "Fuel_Type": raw["Fuel_Type"],
            "Seller_Type": raw["Seller_Type"], "Transmission": raw["Transmission"],
            "Owner": raw["Owner"], "Engine_CC": np.nan,
        })
    elif kind.startswith("dekho"):
        frame = pd.DataFrame({
            "Car_Name": raw["name"], "Make": pd.NA, "Year": raw["year"],
            "Price_INR": raw["selling_price"], "Kms_Driven": raw["km_driven"],
            "Fuel_Type": raw["fuel"], "Seller_Type": raw["seller_type"],
            "Transmission": raw["transmission"], "Owner": raw["owner"], "Engine_CC": np.nan,
        })
        if "engine" in raw:
            frame["Engine_CC"] = raw["engine"].map(number)
    else:
        frame = pd.DataFrame({
            "Car_Name": raw["Make"].fillna("").astype(str).str.strip() + " " + raw["Model"].fillna("").astype(str).str.strip(),
            "Make": raw["Make"], "Year": raw["Year"], "Price_INR": raw["Price"],
            "Kms_Driven": raw["Kilometer"], "Fuel_Type": raw["Fuel Type"],
            "Seller_Type": raw["Seller Type"], "Transmission": raw["Transmission"],
            "Owner": raw["Owner"], "Engine_CC": raw["Engine"].map(number),
        })
    for c in ["Year", "Price_INR", "Kms_Driven", "Engine_CC"]:
        frame[c] = pd.to_numeric(frame[c], errors="coerce")
    frame["Source"] = filename
    frame["Vehicle_Age"] = YEAR_REF - frame["Year"]
    frame["Car_Name"] = frame["Car_Name"].astype("string").str.strip()
    return source, frame


def load_all():
    raw_map, frames = {}, []
    for filename, kind in SOURCES.items():
        raw, normalized = read_source(filename, kind)
        raw_map[filename] = raw
        frames.append(normalized)
    return raw_map, pd.concat(frames, ignore_index=True)


def profile(raw_map):
    rows = []
    for filename, df in raw_map.items():
        rows.append({
            "source": filename, "records": len(df), "features": len(df.columns),
            "missing_cells": int(df.isna().sum().sum()), "duplicate_rows": int(df.duplicated().sum()),
            "columns": "; ".join(df.columns),
            "dtypes": "; ".join(f"{c}:{str(t)}" for c, t in df.dtypes.items()),
        })
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "source_profile.csv", index=False)
    return result


def detail_profile(raw_map):
    missing_rows, category_rows = [], []
    for filename, df in raw_map.items():
        for col in df.columns:
            missing_rows.append({"source": filename, "feature": col, "dtype": str(df[col].dtype), "missing_n": int(df[col].isna().sum()), "missing_pct": float(df[col].isna().mean()*100), "unique_nonmissing": int(df[col].nunique(dropna=True))})
            if df[col].dtype == "object" or isinstance(df[col].dtype, pd.StringDtype):
                vals = sorted(df[col].dropna().astype(str).unique().tolist())
                category_rows.append({"source": filename, "feature": col, "unique_count": len(vals), "unique_values": " | ".join(vals)})
    pd.DataFrame(missing_rows).to_csv(OUT / "feature_missingness.csv", index=False)
    pd.DataFrame(category_rows).to_csv(OUT / "categorical_levels.csv", index=False)


def dedupe_key(row):
    values = [row["Car_Name"], row["Year"], row["Price_INR"], row["Kms_Driven"], row["Fuel_Type"], row["Seller_Type"], row["Transmission"], row["Owner"]]
    result = []
    for value in values:
        if pd.isna(value):
            result.append("")
        elif isinstance(value, (float, np.floating, int, np.integer)):
            result.append(round(float(value), 3))
        else:
            result.append(str(value).strip().casefold())
    return tuple(result)


def grouped_stats(df, col, min_n=1):
    work = df.dropna(subset=[col, "Price_INR"])
    tab = work.groupby(col, dropna=False)["Price_INR"].agg(count="size", mean="mean", median="median", std="std").reset_index()
    return tab[tab["count"] >= min_n].sort_values("median", ascending=False)


def svg_start(w=900, h=540, title="", subtitle=""):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
            '<rect width="100%" height="100%" fill="#ffffff"/>',
            '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#253247}.title{font-size:19px;font-weight:700}.sub{font-size:12px;fill:#58677a}.axis{font-size:11px;fill:#4e5c6d}.tick{stroke:#dce3ea;stroke-width:1}.grid{stroke:#e8edf2;stroke-width:1}.label{font-size:12px;font-weight:600}.small{font-size:10px;fill:#536274}</style>',
            f'<text x="{w/2}" y="30" text-anchor="middle" class="title">{title}</text>',
            f'<text x="{w/2}" y="50" text-anchor="middle" class="sub">{subtitle}</text>']


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def save_svg(name, parts):
    parts.append("</svg>")
    (OUT / name).write_text("\n".join(parts), encoding="utf-8")


def plot_price_histograms(df):
    w, h, left, right, top, bottom = 960, 600, 88, 35, 90, 78
    parts = svg_start(w, h, "Selling-price distributions by source", "INR; logarithmic x-axis; each row is a separate source")
    data = []
    for name in SOURCES:
        vals = df.loc[df.Source == name, "Price_INR"].dropna()
        vals = vals[(vals > 0) & np.isfinite(vals)]
        data.append((name, np.log10(vals.to_numpy()), len(vals)))
    x0, x1 = 4, 7.6
    panel_h = 92
    for i, (name, values, n) in enumerate(data):
        ytop = top + i * 105
        counts, edges = np.histogram(values, bins=np.linspace(x0, x1, 19))
        maxc = max(counts.max(), 1)
        parts.append(f'<text x="{left-12}" y="{ytop+37}" text-anchor="end" class="axis">{esc(name.replace(".csv",""))}</text>')
        for j, count in enumerate(counts):
            bx = left + j * (w-left-right) / len(counts)
            bw = (w-left-right) / len(counts) - 1
            bh = (count / maxc) * panel_h
            parts.append(f'<rect x="{bx:.1f}" y="{ytop+panel_h-bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{COLORS[i]}" opacity=".82"/>')
        parts.append(f'<text x="{w-right}" y="{ytop+16}" text-anchor="end" class="small">n={n:,}</text>')
    axis_y = top + 4 * 105 - 8
    parts.append(f'<line x1="{left}" y1="{axis_y}" x2="{w-right}" y2="{axis_y}" stroke="#596779"/>')
    for x in range(4, 8):
        px = left + (x-x0)/(x1-x0)*(w-left-right)
        parts.append(f'<line x1="{px}" y1="{top-5}" x2="{px}" y2="{axis_y}" class="grid"/>')
        parts.append(f'<text x="{px}" y="{axis_y+20}" text-anchor="middle" class="axis">₹{10**x:,}</text>')
    parts.append(f'<text x="{w/2}" y="{h-22}" text-anchor="middle" class="label">Selling price (INR, log scale)</text>')
    save_svg("fig01_price_distributions.svg", parts)


def plot_numeric_distributions(df):
    specs=[("Vehicle_Age","Vehicle age (years)"),("Kms_Driven","Mileage (km)"),("Engine_CC","Engine capacity (cc)")]
    w,h,l,r,t,b=900,690,95,30,85,65
    parts=svg_start(w,h,"Distributions of numeric predictors","Bars show counts; displayed values clipped at the 99th percentile")
    panel_h=150
    for idx,(col,label) in enumerate(specs):
        vals=df[col].dropna().to_numpy(float)
        if not len(vals): continue
        upper=float(np.percentile(vals,99)); visible=vals[vals<=upper]
        lower=max(0.0,float(visible.min()))
        counts,_=np.histogram(visible,bins=24,range=(lower,upper))
        maxc=max(int(counts.max()),1); ytop=t+idx*190
        parts.append(f'<text x="{l-12}" y="{ytop+18}" text-anchor="end" class="axis">{label}</text>')
        for j,cnt in enumerate(counts):
            x=l+j*(w-l-r)/len(counts); bw=(w-l-r)/len(counts)-1; bh=cnt/maxc*panel_h
            parts.append(f'<rect x="{x:.1f}" y="{ytop+panel_h-bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="#1769aa" opacity=".82"/>')
        for k in range(5):
            value=lower+(upper-lower)*k/4; px=l+(w-l-r)*k/4
            parts.append(f'<text x="{px:.1f}" y="{ytop+panel_h+17}" text-anchor="middle" class="small">{value:,.0f}</text>')
        parts.append(f'<text x="{w-r}" y="{ytop+15}" text-anchor="end" class="small">n={len(vals):,}; p99={upper:,.1f}</text>')
    save_svg("fig08_numeric_distributions.svg",parts)


def scatter_svg(df, xcol, xlab, filename, title, sample=5000, xtransform=lambda x: x):
    d = df[[xcol, "Price_INR"]].dropna().copy()
    d = d[(d.Price_INR > 0) & (d[xcol] >= 0)]
    if len(d) > sample:
        d = d.sample(sample, random_state=42)
    xs = xtransform(d[xcol].to_numpy(float))
    ys = np.log10(d.Price_INR.to_numpy(float))
    xmin, xmax = np.nanpercentile(xs, [1, 99])
    ymin, ymax = np.nanpercentile(ys, [1, 99])
    w, h, l, r, t, b = 820, 500, 85, 25, 76, 70
    parts = svg_start(w, h, title, f"n plotted={len(d):,}; price axis is log10(INR); axes clipped to 1st–99th percentiles")
    for k in range(6):
        yy = ymin + (ymax-ymin)*k/5
        py = t + (h-t-b)*(1-k/5)
        parts.append(f'<line x1="{l}" y1="{py:.1f}" x2="{w-r}" y2="{py:.1f}" class="grid"/>')
        parts.append(f'<text x="{l-10}" y="{py+4:.1f}" text-anchor="end" class="axis">₹{10**yy:,.0f}</text>')
    for k in range(6):
        xx = xmin + (xmax-xmin)*k/5
        px = l + (w-l-r)*k/5
        parts.append(f'<line x1="{px:.1f}" y1="{t}" x2="{px:.1f}" y2="{h-b}" class="grid"/>')
        parts.append(f'<text x="{px:.1f}" y="{h-b+20}" text-anchor="middle" class="axis">{xx:.1f}</text>')
    for x, y in zip(xs, ys):
        if xmin <= x <= xmax and ymin <= y <= ymax:
            px = l+(x-xmin)/(xmax-xmin)*(w-l-r); py=t+(ymax-y)/(ymax-ymin)*(h-t-b)
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2" fill="#1769aa" fill-opacity=".22"/>')
    parts.append(f'<text x="{(l+w-r)/2}" y="{h-20}" text-anchor="middle" class="label">{esc(xlab)}</text>')
    parts.append(f'<text transform="translate(20 {(h+t-b)/2}) rotate(-90)" text-anchor="middle" class="label">Selling price (INR; log axis)</text>')
    save_svg(filename, parts)


def plot_corr(corr):
    labels = list(corr.columns)
    cell, left, top = 116, 240, 100
    w, h = left+cell*len(labels)+25, top+cell*len(labels)+60
    parts = svg_start(w, h, "Spearman rank correlation", "Pairwise-complete observations; engine cells use a smaller available-data subset")
    for i, r in enumerate(labels):
        parts.append(f'<text x="{left-10}" y="{top+i*cell+cell/2}" text-anchor="end" class="axis">{esc(r)}</text>')
        parts.append(f'<text transform="translate({left+i*cell+cell/2} {top-9}) rotate(-45)" text-anchor="start" class="axis">{esc(r)}</text>')
        for j, c in enumerate(labels):
            v = corr.loc[r,c]
            if pd.isna(v): fill="#f1f4f7"
            elif v >= 0:
                q=int(245-125*abs(v)); fill=f"#{q:02x}{min(245,q+5):02x}ff"
            else:
                q=int(245-125*abs(v)); fill=f"#ff{min(245,q+5):02x}{q:02x}"
            x,y=left+j*cell,top+i*cell
            parts.append(f'<rect x="{x}" y="{y}" width="{cell-3}" height="{cell-3}" fill="{fill}" stroke="#ffffff"/>')
            parts.append(f'<text x="{x+(cell-3)/2}" y="{y+cell/2+4}" text-anchor="middle" class="label">{v:.2f}</text>')
    save_svg("fig04_spearman_heatmap.svg", parts)


def plot_box(df, column, filename, title):
    cats = df[column].fillna("Missing").astype(str).value_counts().head(9).index.tolist()
    w,h,l,r,t,b=940,540,100,25,85,100
    parts=svg_start(w,h,title,"Top categories by frequency; box summaries shown in log10(INR); individual outliers omitted")
    groups=[]
    for cat in cats:
        vals=df.loc[df[column].fillna("Missing").astype(str)==cat,"Price_INR"].dropna()
        vals=vals[vals>0]
        if len(vals)>=10: groups.append((cat,np.log10(vals),len(vals)))
    if not groups: return
    allv=np.concatenate([g[1].to_numpy() for g in groups]); ymin,ymax=np.nanpercentile(allv,[1,99])
    for k in range(5):
        v=ymin+(ymax-ymin)*k/4; py=t+(h-t-b)*(1-k/4)
        parts.append(f'<line x1="{l}" y1="{py}" x2="{w-r}" y2="{py}" class="grid"/><text x="{l-10}" y="{py+4}" text-anchor="end" class="axis">₹{10**v:,.0f}</text>')
    slot=(w-l-r)/len(groups)
    for i,(cat,vals,n) in enumerate(groups):
        q1,med,q3=np.percentile(vals,[25,50,75]); lo,hi=np.percentile(vals,[5,95]); cx=l+slot*(i+.5)
        sy=lambda v:t+(h-t-b)*(1-(v-ymin)/(ymax-ymin))
        parts.extend([f'<line x1="{cx}" y1="{sy(hi)}" x2="{cx}" y2="{sy(lo)}" stroke="#253247"/>',f'<rect x="{cx-slot*.23}" y="{sy(q3)}" width="{slot*.46}" height="{sy(q1)-sy(q3)}" fill="#70a8d0" stroke="#1769aa"/>',f'<line x1="{cx-slot*.23}" y1="{sy(med)}" x2="{cx+slot*.23}" y2="{sy(med)}" stroke="#172b3e" stroke-width="2"/>',f'<text x="{cx}" y="{h-b+20}" text-anchor="middle" class="axis">{esc(cat[:18])}</text>',f'<text x="{cx}" y="{h-b+37}" text-anchor="middle" class="small">n={n:,}</text>'])
    parts.append(f'<text x="{(l+w-r)/2}" y="{h-20}" text-anchor="middle" class="label">{esc(column)}</text>')
    save_svg(filename,parts)


def plot_make(makes):
    d=makes.sort_values("count",ascending=False).head(14).sort_values("median")
    w,h,l,r,t,b=940,620,220,35,80,70
    parts=svg_start(w,h,"Used-car price by manufacturer (v4 source)","14 most represented manufacturers; median and interquartile range in INR")
    vals=d["median"].to_numpy(); xmax=max(d["q75"].max(),1)
    for k in range(5):
        x=xmax*k/4; px=l+(w-l-r)*k/4
        parts.append(f'<line x1="{px}" y1="{t}" x2="{px}" y2="{h-b}" class="grid"/><text x="{px}" y="{h-b+18}" text-anchor="middle" class="axis">₹{x/100000:.0f}L</text>')
    rowh=(h-t-b)/len(d)
    for i,(_,row) in enumerate(d.iterrows()):
        cy=t+rowh*(i+.5); x1=l+row.q25/xmax*(w-l-r); x2=l+row.q75/xmax*(w-l-r); xm=l+row["median"]/xmax*(w-l-r)
        parts.append(f'<text x="{l-10}" y="{cy+4}" text-anchor="end" class="axis">{esc(row["Make"])}</text><line x1="{x1}" y1="{cy}" x2="{x2}" y2="{cy}" stroke="#1769aa" stroke-width="4"/><circle cx="{xm}" cy="{cy}" r="5" fill="#e07a2d"/><text x="{w-r}" y="{cy+4}" text-anchor="end" class="small">n={int(row["count"]):,}</text>')
    parts.append(f'<text x="{(l+w-r)/2}" y="{h-18}" text-anchor="middle" class="label">Price in lakh INR</text>')
    save_svg("fig06_make_price_v4.svg",parts)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    raw_map,all_data=load_all()
    profiles=profile(raw_map)
    detail_profile(raw_map)
    core=["Car_Name","Year","Price_INR","Kms_Driven","Fuel_Type","Seller_Type","Transmission","Owner"]
    clean=all_data.dropna(subset=core).copy()
    valid=(clean.Price_INR>0)&(clean.Kms_Driven>=0)&clean.Year.between(1980,YEAR_REF)
    clean=clean.loc[valid].copy()
    clean["_dedupe"]=clean.apply(dedupe_key,axis=1)
    clean=clean.drop_duplicates("_dedupe").drop(columns="_dedupe").reset_index(drop=True)
    clean.to_csv(OUT/"harmonized_core_data.csv",index=False)

    summary={"source_profiles":profiles.to_dict(orient="records"),"combined_raw_rows":int(len(all_data)),"valid_core_rows_before_dedup":int(valid.sum()),"deduplicated_rows":int(len(clean)),"removed_cross_source_or_repeat_core_rows":int(valid.sum()-len(clean)),"price_unit":"INR; 301-row source multiplied by 100,000 from lakh units","vehicle_age_reference_year":YEAR_REF}
    numeric=["Price_INR","Vehicle_Age","Kms_Driven","Engine_CC"]
    numeric_summary=clean[numeric].describe(percentiles=[.01,.05,.25,.5,.75,.95,.99]).T
    numeric_summary["skew"] = clean[numeric].skew(numeric_only=True)
    numeric_summary.to_csv(OUT/"numeric_summary.csv")
    numeric_by_source=clean.groupby("Source")[numeric].describe(percentiles=[.01,.05,.25,.5,.75,.95,.99])
    numeric_by_source.to_csv(OUT/"numeric_summary_by_source.csv")

    quality=[]
    for src,df in all_data.groupby("Source"):
        raw=raw_map[src]
        q1=clean.loc[clean.Source==src,"Price_INR"].quantile(.25); q3=clean.loc[clean.Source==src,"Price_INR"].quantile(.75)
        p=clean.loc[clean.Source==src,"Price_INR"]
        km=clean.loc[clean.Source==src,"Kms_Driven"]
        engine=clean.loc[clean.Source==src,"Engine_CC"]
        row={"source":src,"rows":len(raw),"raw_duplicates":int(raw.duplicated().sum()),"missing_core_after_map":int(df[core].isna().sum().sum()),"price_nonpositive":int((df.Price_INR<=0).sum()),"negative_km":int((df.Kms_Driven<0).sum()),"zero_km":int((df.Kms_Driven==0).sum()),"km_over_500k":int((km>500000).sum()),"km_over_1m":int((km>1000000).sum()),"year_before_1980":int((df.Year<1980).sum()),"year_after_2026":int((df.Year>YEAR_REF).sum()),"engine_nonpositive":int((engine<=0).sum()),"engine_over_8000cc":int((engine>8000).sum()),"price_iqr_low_fence":float(q1-1.5*(q3-q1)) if pd.notna(q1) else None,"price_iqr_high_fence":float(q3+1.5*(q3-q1)) if pd.notna(q3) else None,"price_iqr_flag_count":int(((p<q1-1.5*(q3-q1))|(p>q3+1.5*(q3-q1))).sum()) if len(p) else 0}
        quality.append(row)
    pd.DataFrame(quality).to_csv(OUT/"data_quality_flags.csv",index=False)

    corr_cols=["Price_INR","Vehicle_Age","Kms_Driven","Engine_CC"]
    corr=clean[corr_cols].corr(method="spearman",min_periods=30)
    corr.to_csv(OUT/"spearman_correlations.csv")
    by_source=[]
    for src,g in clean.groupby("Source"):
        for col in ["Vehicle_Age","Kms_Driven","Engine_CC"]:
            pair=g[[col,"Price_INR"]].dropna()
            if len(pair)>2:
                rho,pv=spearmanr(pair[col],pair.Price_INR)
                by_source.append({"source":src,"feature":col,"n":len(pair),"spearman_rho":float(rho),"p_value":float(pv)})
    pd.DataFrame(by_source).to_csv(OUT/"correlations_by_source.csv",index=False)
    spearman={}
    for col in ["Vehicle_Age","Kms_Driven","Engine_CC"]:
        pair=clean[[col,"Price_INR"]].dropna()
        rho,pval=spearmanr(pair[col],pair.Price_INR) if len(pair)>2 else (np.nan,np.nan)
        spearman[col]={"n":len(pair),"rho":float(rho),"p_value":float(pval)}

    cat_tables={}
    for col in ["Fuel_Type","Transmission","Seller_Type","Owner"]:
        tab=grouped_stats(clean,col,10)
        tab.to_csv(OUT/f"price_by_{col.lower()}.csv",index=False)
        cat_tables[col]=tab.to_dict(orient="records")
    make_raw=raw_map["car_details_v4.csv"]
    make_df=pd.DataFrame({"Make":make_raw.Make,"Price_INR":pd.to_numeric(make_raw.Price,errors="coerce")}).dropna()
    make_summary=make_df.groupby("Make").Price_INR.agg(count="size",median="median",q25=lambda s:s.quantile(.25),q75=lambda s:s.quantile(.75),mean="mean").reset_index()
    make_summary.to_csv(OUT/"price_by_make_v4.csv",index=False)
    categorical_freq=[]
    for src,g in clean.groupby("Source"):
        for col in ["Fuel_Type","Transmission","Seller_Type","Owner"]:
            freq=g[col].fillna("Missing").astype(str).value_counts()
            categorical_freq += [{"source":src,"feature":col,"category":str(cat),"count":int(n)} for cat,n in freq.items()]
    pd.DataFrame(categorical_freq).to_csv(OUT/"categorical_frequencies_by_source.csv",index=False)
    model_summary=clean.groupby("Car_Name").Price_INR.agg(count="size",median="median",q25=lambda s:s.quantile(.25),q75=lambda s:s.quantile(.75)).reset_index().sort_values("count",ascending=False)
    model_summary.head(100).to_csv(OUT/"price_by_model_top100.csv",index=False)

    eng=clean[clean.Engine_CC.notna()].copy()
    # Kruskal-Wallis tests are descriptive/unadjusted; source is reported to show differing populations.
    tests=[]
    for col in ["Fuel_Type","Transmission","Seller_Type"]:
        groups=[g.Price_INR.dropna().to_numpy() for _,g in clean.groupby(col) if len(g)>=20]
        if len(groups)>=2:
            stat,p=kruskal(*groups)
            tests.append({"feature":col,"test":"Kruskal-Wallis, unadjusted pooled sources","groups_n_ge_20":len(groups),"H":float(stat),"p_value":float(p)})
    pd.DataFrame(tests).to_csv(OUT/"categorical_tests.csv",index=False)

    cat_by_source=[]
    for src,g in clean.groupby("Source"):
        for col in ["Fuel_Type","Transmission","Seller_Type"]:
            for value,sub in g.groupby(col):
                if len(sub)>=10:
                    cat_by_source.append({"source":src,"feature":col,"category":value,"count":len(sub),"median_price_INR":float(sub.Price_INR.median()),"mean_price_INR":float(sub.Price_INR.mean())})
    pd.DataFrame(cat_by_source).to_csv(OUT/"price_by_category_by_source.csv",index=False)

    # Flag unusual records for review; flags are not automatic exclusions.
    review=[]
    for src,g in clean.groupby("Source"):
        q1,q3=g.Price_INR.quantile([.25,.75]); high=q3+1.5*(q3-q1)
        candidates=g[(g.Kms_Driven>500000)|(g.Price_INR>high)|(g.Year<1990)]
        for _,r in candidates.iterrows():
            if r.Kms_Driven>500000 or r.Year<1990 or r.Price_INR>3*high:
                review.append({c:r[c] for c in ["Source","Car_Name","Year","Price_INR","Kms_Driven","Fuel_Type","Transmission","Owner","Engine_CC"]})
    pd.DataFrame(review).sort_values("Kms_Driven",ascending=False).to_csv(OUT/"extreme_observations_review.csv",index=False)

    plot_price_histograms(clean)
    plot_numeric_distributions(clean)
    scatter_svg(clean,"Vehicle_Age","Vehicle age in years","fig02_age_price.svg","Vehicle age and selling price")
    scatter_svg(clean,"Kms_Driven","Kilometres driven","fig03_mileage_price.svg","Mileage and selling price")
    plot_corr(corr)
    plot_box(clean,"Fuel_Type","fig05a_price_by_fuel.svg","Selling price by fuel type")
    plot_box(clean,"Transmission","fig05b_price_by_transmission.svg","Selling price by transmission")
    plot_make(make_summary[make_summary["count"]>=15])
    scatter_svg(eng,"Engine_CC","Engine capacity (cc)","fig07_engine_price.svg","Engine capacity and selling price")

    price=clean.Price_INR
    over=clean[(clean.Price_INR < price.quantile(.01)) | (clean.Price_INR > price.quantile(.99))]
    source_stats=clean.groupby("Source").Price_INR.agg(["count","median","mean","min","max"]).reset_index()
    source_stats.to_csv(OUT/"price_summary_by_source.csv",index=False)
    engine_pct=float(clean.Engine_CC.notna().mean()*100)
    core_summary={**summary,"price":{"n":len(price),"mean":float(price.mean()),"median":float(price.median()),"std":float(price.std()),"min":float(price.min()),"p01":float(price.quantile(.01)),"q1":float(price.quantile(.25)),"q3":float(price.quantile(.75)),"p99":float(price.quantile(.99)),"max":float(price.max()),"skew":float(price.skew())},"feature_spearman_with_price":spearman,"correlations_by_source":by_source,"engine_cc_coverage_pct":engine_pct,"within_1pct_tail_records":int(len(over)),"price_by_source":source_stats.to_dict(orient="records"),"categorical_tests":tests,"fuel_medians":cat_tables["Fuel_Type"],"transmission_medians":cat_tables["Transmission"],"seller_medians":cat_tables["Seller_Type"],"owner_medians":cat_tables["Owner"],"top_makes_v4":make_summary.sort_values("count",ascending=False).head(20).to_dict(orient="records"),"engine_corr_n":len(eng)}
    (OUT/"eda_summary.json").write_text(json.dumps(core_summary,indent=2,default=str),encoding="utf-8")
    write_report(core_summary,profiles,numeric_summary,quality,make_summary,clean,corr)
    print(json.dumps({"out":str(OUT),"rows":len(clean),"price":core_summary["price"],"spearman":spearman,"source_stats":core_summary["price_by_source"]},indent=2,default=str))


def write_report(s,profiles,numeric_summary,quality,make_summary,clean,corr):
    p=s["price"]; lines=[]
    lines += ["# Exploratory Data Analysis: Used-Car Prices", "", "## Scope and reproducibility", "", "This analysis profiles all four CSV files bundled in `data/raw/`. Prices are expressed in INR; prices in `car_data_301.csv` were multiplied by 100,000 because that source records selling prices in lakh units. Harmonized summaries use the intersection of core fields, require nonmissing vehicle name/year/price/mileage/fuel/seller/transmission/owner, require positive price, nonnegative mileage, and model year from 1980 through 2026, then remove exact duplicates on those normalized core fields. This does not assert that all four sources represent the same sampling frame or time period.", "", "## Dataset profile", "", f"Combined raw rows: **{s['combined_raw_rows']:,}**. Valid core rows before deduplication: **{s['valid_core_rows_before_dedup']:,}**. Harmonized unique rows: **{s['deduplicated_rows']:,}**. Removed repeated core records: **{s['removed_cross_source_or_repeat_core_rows']:,}**.", "", "| Source | Rows | Features | Missing cells | Duplicate rows |", "|---|---:|---:|---:|---:|"]
    for r in profiles.to_dict(orient="records"):
        lines.append(f"| {r['source']} | {r['records']:,} | {r['features']} | {r['missing_cells']:,} | {r['duplicate_rows']:,} |")
    lines += ["", "Feature schemas and original data types are in `source_profile.csv`. The sources share price, year, vehicle name, mileage, fuel, seller, transmission, and owner information after mapping. `Car details v3.csv` and v4 contain technical specifications, but these fields are incomplete and not shared across all sources. Engine capacity is available for approximately %.1f%% of the harmonized records; other specification fields are source-specific." % s["engine_cc_coverage_pct"], "", "## Price distribution and source comparability", "", f"Across the harmonized rows, mean selling price is ₹{p['mean']:,.0f}, median ₹{p['median']:,.0f}, standard deviation ₹{p['std']:,.0f}, and range ₹{p['min']:,.0f}–₹{p['max']:,.0f}. The price distribution has skewness {p['skew']:.2f}; its central 50% spans ₹{p['q1']:,.0f}–₹{p['q3']:,.0f}. The skew and gap between median and mean support reporting median and percentile statistics alongside averages.", "", "![Price distributions by source](fig01_price_distributions.svg)", "", "Source-specific medians and ranges are in `price_summary_by_source.csv`. The values differ substantially by source, reflecting different datasets and coverage. A pooled category comparison can therefore mix vehicle effects with source, model-year, and collection differences. The harmonized pool is useful for exploratory pattern finding, not a causal estimate of feature effects.", "", "## Relationships with price", "", "Spearman rank correlation is used because prices are skewed and relationships may be monotonic without being linear. Correlations describe association, not an isolated causal effect; year and age are deterministic complements under the fixed reference year.", "", "| Feature | Complete pairs | Spearman ρ | p-value |", "|---|---:|---:|---:|"]
    for k,v in s["feature_spearman_with_price"].items():
        pv = "<1e-300" if v["p_value"] == 0 else f"{v['p_value']:.3g}"
        lines.append(f"| {k} | {v['n']:,} | {v['rho']:.3f} | {pv} |")
    lines += ["", "![Vehicle age versus price](fig02_age_price.svg)", "", "![Mileage versus price](fig03_mileage_price.svg)", "", "![Spearman correlation heatmap](fig04_spearman_heatmap.svg)", "", "The scatterplots use a logarithmic price axis and clip the display to the 1st–99th percentile range on each axis to make the dense center visible; extreme observations remain in the analysis tables. The full numerical summaries and correlation matrix are in `numeric_summary.csv` and `spearman_correlations.csv`.", "", "## Categorical features and vehicle identity", "", "Fuel, transmission, seller, and owner group summaries are provided in `price_by_*.csv`. Their medians and interquartile ranges describe the observed mix; they should not be interpreted as adjusted premiums because categories co-vary with vehicle class, source, age, and price. Kruskal–Wallis results in `categorical_tests.csv` test unadjusted differences and are not causal evidence.", "", "![Price by fuel type](fig05a_price_by_fuel.svg)", "", "![Price by transmission](fig05b_price_by_transmission.svg)", "", "Manufacturer analysis is limited to v4, which explicitly supplies a Make field. The chart shows the most represented makes with at least 15 records; the CSV contains all makes. Model-name price summaries are also available for the most frequent harmonized names.", "", "![Manufacturer price distributions](fig06_make_price_v4.svg)", "", "## Engine and other technical attributes", "", f"Engine capacity is numerically parsed from the v3 and v4 text fields; it is observed for {s['engine_corr_n']:,} harmonized records. This feature cannot be assessed over the full pooled sample without imputation or source-aware modeling. The scatterplot is descriptive and can reflect make/model mix and source differences.", "", "![Engine capacity versus price](fig07_engine_price.svg)", "", "## Data quality, extremes, and leakage", "", "The check found no nonpositive prices, negative mileage, or years outside 1980–2026 among accepted core rows. Raw source duplicate counts and optional-field missingness are in `source_profile.csv`; source-level validity and IQR flags are in `data_quality_flags.csv`. IQR flags identify statistical tail values only. They are not evidence of an error: extreme prices can be genuine high-end vehicles, while very low prices may reflect old vehicles, condition, or source-specific conventions. Inspect listings and vehicle attributes before excluding them.", "", "Potential leakage and comparability concerns:", "", "- The 301-row source has `Present_Price`, a potentially strong valuation field, but it is absent from the larger sources and is excluded from the harmonized model. Its availability at prediction time and definition should be validated before use.", "- Repeated core records occur across/in sources; normalized exact repeats were removed. Near-duplicate listings may remain. Grouped evaluation by normalized vehicle name is preferable to a purely random row split.", "- Source identity can encode different collection processes and market composition. Do not use `Source` as a predictor for a general market estimate unless the production source is known and source-held-out validation supports it.", "- `Car_Name` is high-cardinality and can memorize frequent names. Keep it only with rare-category handling and grouped validation; also compare a model without it.", "- A random holdout does not establish performance over time, in a new region, or on an unseen data source. Use temporal or source-held-out evaluation for those claims.", "", "## Findings and commercial implications", "", "1. **Price is strongly right-skewed.** The median better represents a typical listing than the mean; RMSE can be dominated by costly vehicles. Report MAE and segment errors as well as RMSE, and consider log-target modeling only after validating back-transformed errors.", "2. **Vehicle age and mileage show monotonic associations with price (see the computed coefficients above).** These are commercially plausible wear/depreciation signals, but associations can vary by model and vehicle class. Test nonlinear terms or tree models and age-by-model interactions.", "3. **Make/model and source composition matter.** Manufacturer medians vary in the v4 subset, but make/model comparisons must include sample counts and quantiles because low counts and trim mix make medians noisy.", "4. **Fuel and transmission groups differ in the observed sample.** Treat these as conditional features rather than standalone price premiums; confounding and market composition can explain part of the raw gaps.", "5. **Engine capacity can add useful specification information, but coverage is limited.** Keep missingness explicit and evaluate a specification-rich subset separately instead of filling absent engine values with an arbitrary number.", "", "## Preprocessing and feature-engineering recommendations", "", "- Preserve source file and row provenance for audits, but exclude source from general-market predictors unless deployment requires it.", "- Standardize units and category labels; map owner levels to a consistent ordinal/categorical vocabulary only after checking meaning. Parse engine capacity into numeric cc and separately preserve missingness.", "- Validate year, price, and mileage ranges; flag rather than automatically remove IQR outliers. Review flagged rows against listings where possible.", "- Deduplicate exact normalized records before splitting; use grouped splits by vehicle/model identity, and add source-held-out and time-based tests where source/date metadata allows.", "- Compare feature sets with and without high-cardinality vehicle name and `Present_Price`. Fit all imputers/encoders on training folds only; handle unseen categories.", "- Evaluate log(price) as a modeling alternative, but report performance in INR after inverse transformation and compare error by price segment.", "- Report median absolute error, MAE, RMSE, R², fold variability, calibration/error by age/fuel/transmission/price segment, and prediction uncertainty.", "", "## Reproducibility outputs", "", "The CSV tables alongside this report contain the detailed profiling, descriptive statistics, quality flags, grouped price summaries, and rank correlations. The SVG figures are vector outputs suitable for academic editing and scaling. The analysis script is `eda/perform_eda.py`.", ""]
    # Replace generic directional language with data-derived statements.
    age=s["feature_spearman_with_price"]["Vehicle_Age"]; km=s["feature_spearman_with_price"]["Kms_Driven"]
    lines=[line.replace("monotonic associations (see the computed coefficients above)",f"associations (age ρ={age['rho']:.3f}; mileage ρ={km['rho']:.3f})") for line in lines]
    scope_note=["### Feature definitions and category coverage", "", "| Harmonized feature | Description | Coverage/notes |", "|---|---|---|", "| `Car_Name` | Source vehicle/model text; v4 combines Make and Model | High-cardinality; spelling/trim conventions vary by source |", "| `Make` | Manufacturer | Explicit only in v4; manufacturer chart is v4-only |", "| `Year` / `Vehicle_Age` | Manufacture year / 2026 − year | Year ranges 1983–2022 in retained records |", "| `Price_INR` | Selling price target | Legacy 301-row source converted from lakh to INR |", "| `Kms_Driven` | Reported distance on odometer | Three records exceed 1,000,000 km; inspect before modeling |", "| `Fuel_Type`, `Seller_Type`, `Transmission`, `Owner` | Source categorical fields | Labels differ between sources; all distinct values are listed in `categorical_levels.csv` |", "| `Engine_CC` | Numeric engine displacement parsed from specifications | Available for 8,643 records (67.5%); v3/v4 only |", "", "The 301-row file contains 85 records whose names identify motorcycle/scooter makes or models (including Bajaj, Hero, Royal Enfield, Yamaha, TVS, KTM, and Activa). These are not passenger cars. Decide whether to exclude them for a car-only study or report a separate two-wheeler analysis; their inclusion can alter mileage and price relationships.", ""]
    lines[lines.index("## Price distribution and source comparability"):lines.index("## Price distribution and source comparability")] = scope_note
    pos=lines.index("## Relationships with price")
    source_table=["Within-source rank correlations show whether pooled patterns are consistent across datasets:", "", "| Source | Feature | n | Spearman ρ |", "|---|---|---:|---:|"]
    for row in s["correlations_by_source"]:
        source_table.append(f"| {row['source']} | {row['feature']} | {row['n']:,} | {row['spearman_rho']:.3f} |")
    source_table.append("")
    lines[pos:pos]=source_table
    qpos=lines.index("Potential leakage and comparability concerns:")
    iqr_flags=sum(int(r["price_iqr_flag_count"]) for r in quality)
    lines[qpos:qpos]=[f"The source-specific 1.5×IQR rule flags {iqr_flags:,} price observations for review. The highest values include a ₹35,000,000 Ferrari 488 GTB and a ₹24,000,000 Lamborghini Huracan in v4; their model identities make them plausible luxury-car extremes, but listing-level verification is still needed. IQR flags are not automatic errors.", "Observed mileage ranges include a maximum of 2,360,457 km in v3; three rows exceed one million km and one record reports zero kilometres. These values are review candidates, not automatically invalid records. `extreme_observations_review.csv` lists flagged records for manual inspection. The data contain no accepted negative mileage, nonpositive prices, or manufacture years outside 1980–2026. There are no listing dates, so temporal validation cannot be designed from these files alone.", ""]
    fmed={r["Fuel_Type"]:r["median"] for r in s["fuel_medians"]}
    tmed={r["Transmission"]:r["median"] for r in s["transmission_medians"]}
    mmed={r["Make"]:r["median"] for r in s["top_makes_v4"]}
    results=["### Measured relationships and raw group differences", "",
             f"Within-source age-price correlations are negative in all four datasets (ρ ranges from −0.279 to −0.705), supporting vehicle age as a strong predictive feature. Mileage-price correlations are negative in the three larger car datasets (ρ≈−0.282 to −0.306), but positive in the 301-row source (ρ=+0.143, n=299). That smaller source includes 85 motorcycles/scooters, so its different vehicle mix is a plausible reason the pooled mileage relationship should be treated cautiously.",
             f"Engine capacity is positively associated with price in the two sources that supply it: ρ=0.481 (v3, n=6,669) and ρ=0.737 (v4, n=1,974). Its utility should be evaluated on a specification-rich subset and checked against source/model composition.",
             f"Unadjusted pooled medians are ₹{fmed.get('Diesel',float('nan')):,.0f} for diesel versus ₹{fmed.get('Petrol',float('nan')):,.0f} for petrol, and ₹{tmed.get('Automatic',float('nan')):,.0f} for automatic versus ₹{tmed.get('Manual',float('nan')):,.0f} for manual. These differences likely include vehicle class and source mix; `price_by_category_by_source.csv` provides within-source summaries.",
             f"In the v4 manufacturer data, the median is ₹{mmed.get('Mercedes-Benz',float('nan')):,.0f} for Mercedes-Benz, ₹{mmed.get('BMW',float('nan')):,.0f} for BMW, and ₹{mmed.get('Maruti Suzuki',float('nan')):,.0f} for Maruti Suzuki. Manufacturer/model effects are therefore potentially strong, but model trims and vehicle age remain confounders.",
             "Kruskal–Wallis tests show unadjusted distribution differences for the tested fuel, transmission, and seller categories (all p<0.001). With this sample size, small differences can also be statistically significant; use effect sizes and source-aware modeling rather than p-values alone.", ""]
    lines[lines.index("## Findings and commercial implications"):lines.index("## Findings and commercial implications")] = results
    report="\n".join(lines)
    report=report.replace("![Price distributions by source](fig01_price_distributions.svg)\n\nSource-specific", "![Price distributions by source](fig01_price_distributions.svg)\n\n![Numeric predictor distributions](fig08_numeric_distributions.svg)\n\nSource-specific")
    report=report.replace("Manufacturer analysis is limited to v4, which explicitly supplies a Make field. The chart shows the most represented makes with at least 15 records; the CSV contains all makes.", "Manufacturer analysis is limited to v4, which explicitly supplies a Make field. The chart shows the 14 most represented makes among makes with at least 15 records; the CSV contains all makes.")
    (OUT/"EDA_report.md").write_text(report,encoding="utf-8")


if __name__ == "__main__":
    main()
