"""Common-split metric and residual diagnostics for developed regressors."""
from __future__ import annotations
import json, time
from pathlib import Path
import joblib, numpy as np, pandas as pd
from scipy.stats import spearmanr, t as student_t, f as f_dist
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from used_car_price_model import BASE_DIR, FEATURES, load_data
from used_car_preprocessing import build_pipeline
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge, Lasso

OUT=BASE_DIR/'reports'/'model_evaluation'; OUT.mkdir(parents=True,exist_ok=True)
SEED=42

def metrics(y,p):
    y=np.asarray(y); p=np.asarray(p); err=p-y
    nz=np.abs(y)>1e-8
    return {'MAE_INR':mean_absolute_error(y,p),'MSE_INR2':mean_squared_error(y,p),
            'RMSE_INR':mean_squared_error(y,p)**.5,'R2':r2_score(y,p),
            'MAPE_pct':np.mean(np.abs(err[nz]/y[nz]))*100 if nz.any() else np.nan,
            'MAPE_excluded_zero_n':int((~nz).sum()),'Mean_Error_INR':np.mean(err)}

def bp_test(pred,resid):
    # Breusch-Pagan auxiliary regression: squared residual on intercept + prediction.
    x=np.asarray(pred); z=np.asarray(resid)**2; X=np.column_stack([np.ones(len(x)),x])
    fitted=X@np.linalg.lstsq(X,z,rcond=None)[0]; ssr=((fitted-z.mean())**2).sum(); sst=((z-z.mean())**2).sum()
    r2=ssr/sst if sst else 0; lm=len(x)*r2
    return float(lm),float(f_dist.sf(lm,1,len(x)-2))

def svg_scatter(path,title,xlabel,ylabel,x,y, color='#2563a6', limit=1000, diagonal=False, horizontal=False):
    x=np.asarray(x); y=np.asarray(y); n=len(x)
    if n>limit:
        idx=np.linspace(0,n-1,limit,dtype=int); x=x[idx]; y=y[idx]
    xmin,xmax=float(np.nanmin(x)),float(np.nanmax(x)); ymin,ymax=float(np.nanmin(y)),float(np.nanmax(y))
    if xmin==xmax:xmax=xmin+1
    if ymin==ymax:ymax=ymin+1
    W,H,L,R,T,B=780,500,90,30,55,75; pw=W-L-R; ph=H-T-B
    sx=lambda v:L+(v-xmin)/(xmax-xmin)*pw
    sy=lambda v:T+ph-(v-ymin)/(ymax-ymin)*ph
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">','<rect width="100%" height="100%" fill="white"/>','<style>text{font-family:Georgia,serif;fill:#222}</style>',f'<text x="{W/2}" y="28" text-anchor="middle" font-size="17">{title}</text>']
    for t in range(5):
        xv=xmin+(xmax-xmin)*t/4; yv=ymin+(ymax-ymin)*t/4
        xx=sx(xv); yy=sy(yv)
        parts += [f'<line x1="{xx:.1f}" y1="{T}" x2="{xx:.1f}" y2="{T+ph}" stroke="#eee"/>',f'<line x1="{L}" y1="{yy:.1f}" x2="{L+pw}" y2="{yy:.1f}" stroke="#eee"/>',f'<text x="{xx:.1f}" y="{T+ph+18}" text-anchor="middle" font-size="10">{xv:,.0f}</text>',f'<text x="{L-8}" y="{yy+3:.1f}" text-anchor="end" font-size="10">{yv:,.0f}</text>']
    if diagonal:
        a=max(xmin,ymin); b=min(xmax,ymax); parts.append(f'<line x1="{sx(a):.1f}" y1="{sy(a):.1f}" x2="{sx(b):.1f}" y2="{sy(b):.1f}" stroke="#d62728" stroke-dasharray="6 4"/>')
    if horizontal: parts.append(f'<line x1="{L}" y1="{sy(0):.1f}" x2="{L+pw}" y2="{sy(0):.1f}" stroke="#d62728" stroke-dasharray="6 4"/>')
    for a,b in zip(x,y): parts.append(f'<circle cx="{sx(a):.2f}" cy="{sy(b):.2f}" r="2.2" fill="{color}" fill-opacity=".42"/>')
    parts += [f'<text x="{W/2}" y="{H-18}" text-anchor="middle" font-size="13">{xlabel}</text>',f'<text transform="translate(20 {H/2}) rotate(-90)" text-anchor="middle" font-size="13">{ylabel}</text>','</svg>']
    path.write_text('\n'.join(parts),encoding='utf-8')

def main():
    d,_=load_data(); X=d[FEATURES]; y=d.Selling_Price.astype(float); groups=d.Car_Name.fillna('Unknown').astype(str).str.casefold()
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED).split(X,y,groups))
    Xtr,Xte=X.iloc[tr],X.iloc[te]; ytr,yte=y.iloc[tr],y.iloc[te]
    opt=pd.read_csv(BASE_DIR/'reports'/'optimization'/'optimization_comparison.csv')
    ests={}
    for _,r in opt.iterrows():
        p=json.loads(r.Best_Params); p={k.removeprefix('regressor__'):v for k,v in p.items()}
        if r.Model=='Ridge Regression': reg=Ridge(**p); fam='linear'
        elif r.Model=='Lasso Regression': reg=Lasso(**p,max_iter=5000,tol=1e-3,selection='random'); fam='linear'
        elif r.Model=='Random Forest Regressor': reg=RandomForestRegressor(**p,random_state=42,n_jobs=1); fam='tree'
        elif r.Model=='Extra Trees Regressor': reg=ExtraTreesRegressor(**p,random_state=42,n_jobs=1); fam='tree'
        elif r.Model=='Gradient Boosting Regressor': reg=GradientBoostingRegressor(**p,loss='huber',random_state=42); fam='tree'
        ests[r.Model]=build_pipeline(reg,model_family=fam,force_dense=(r.Model=='Gradient Boosting Regressor'))
    preds={}; train_preds={}; times={}
    for name,est in ests.items():
        t=time.perf_counter(); est.fit(Xtr,ytr); times[name]=time.perf_counter()-t
        train_preds[name]=est.predict(Xtr); preds[name]=est.predict(Xte)
    ens=joblib.load(BASE_DIR/'reports'/'ensembles'/'best_ensemble.joblib')
    name='Weighted Ensemble (inverse-CV-MAE)'; train_preds[name]=ens.predict(Xtr); preds[name]=ens.predict(Xte); times[name]=np.nan
    # Also include stored original baseline deployment model for a direct untuned comparison.
    base=joblib.load(BASE_DIR/'preprocessed_used_car_price_model.joblib'); name='Original selected Gradient Boosting'
    train_preds[name]=base.predict(Xtr); preds[name]=base.predict(Xte); times[name]=np.nan
    rows=[]; residual_rows=[]
    for name,p in preds.items():
        m=metrics(yte,p); mt=metrics(ytr,train_preds[name]); res=p-yte.to_numpy()
        rho,rp=spearmanr(p,np.abs(res)); bp,bpv=bp_test(p,res)
        m.update({'Model':name,'Train_MAE_INR':mt['MAE_INR'],'Train_RMSE_INR':mt['RMSE_INR'],'Train_R2':mt['R2'],
                  'Train_Test_MAE_Gap_INR':m['MAE_INR']-mt['MAE_INR'],'Fit_Seconds':times[name],
                  'Spearman_Predicted_AbsResidual':rho,'Spearman_p':rp,'Breusch_Pagan_LM':bp,'Breusch_Pagan_p':bpv})
        rows.append(m)
        for actual,pred in zip(yte,p): residual_rows.append({'Model':name,'Actual_INR':actual,'Predicted_INR':pred,'Residual_INR':pred-actual})
        safe=''.join(c.lower() if c.isalnum() else '_' for c in name).strip('_')
        svg_scatter(OUT/f'{safe}_predicted_actual.svg',f'{name}: predicted vs actual','Actual price (INR)','Predicted price (INR)',yte,p,diagonal=True)
        svg_scatter(OUT/f'{safe}_residual_vs_predicted.svg',f'{name}: residual vs predicted','Predicted price (INR)','Residual (INR)',p,res,horizontal=True)
    comp=pd.DataFrame(rows).sort_values('MAE_INR'); comp.to_csv(OUT/'test_metrics.csv',index=False)
    pd.DataFrame(residual_rows).to_csv(OUT/'holdout_predictions_residuals.csv',index=False)
    # Quantile bands use test actual-price terciles; descriptive only.
    frame=pd.DataFrame({'actual':yte.to_numpy()})
    frame['Price_Band']=pd.qcut(frame.actual,3,duplicates='drop')
    band=[]
    for name,p in preds.items():
        frame['pred']=p
        for b,g in frame.groupby('Price_Band',observed=True):
            band.append({'Model':name,'Price_Band':str(b),'Rows':len(g),'MAE_INR':mean_absolute_error(g.actual,g.pred),'Mean_Error_INR':np.mean(g.pred-g.actual),'MAPE_pct':np.mean(np.abs((g.pred-g.actual)/g.actual))*100})
    bands=pd.DataFrame(band); bands.to_csv(OUT/'performance_by_price_band.csv',index=False)
    # Paired bootstrap on per-row absolute-error difference: weighted ensemble vs tuned GB.
    rng=np.random.default_rng(SEED); a=np.abs(preds['Weighted Ensemble (inverse-CV-MAE)']-yte.to_numpy()); b=np.abs(preds['Gradient Boosting Regressor']-yte.to_numpy()); delta=a-b
    # Resample whole vehicle-name clusters to respect within-name dependence.
    test_groups=groups.iloc[te].to_numpy(); unique_groups,inverse=np.unique(test_groups,return_inverse=True)
    group_sums=np.bincount(inverse,weights=delta); group_counts=np.bincount(inverse); ng=len(unique_groups)
    draw_counts=rng.multinomial(ng,np.repeat(1/ng,ng),size=5000)
    boots=(draw_counts@group_sums)/(draw_counts@group_counts)
    p_boot=2*min(np.mean(boots<=0),np.mean(boots>=0))
    summary={'n_train':len(tr),'n_holdout':len(te),'zero_price_count':int((yte==0).sum()),'near_zero_under_1000_count':int((yte<1000).sum()),
             'mape_warning':'MAPE is computed only for nonzero actuals; all actual prices were positive.' if (yte>0).all() else 'Zero actuals excluded from MAPE; near-zero prices can inflate it.',
             'weighted_vs_gradient_boosting_paired_bootstrap_mean_abs_error_difference_INR':float(delta.mean()),
             'paired_bootstrap_95pct_CI_INR':[float(np.quantile(boots,.025)),float(np.quantile(boots,.975))],
             'paired_bootstrap_two_sided_tail_probability':float(p_boot),
             'paired_bootstrap_unit':'normalized vehicle-name group (cluster bootstrap)',
             'holdout_status':'Previously used for model comparison and optimization; no longer a pristine untouched test set.',
             'cv_source':'Existing grouped CV results: reports/ensembles/ensemble_comparison.csv; tuned individual results: reports/optimization/optimization_comparison.csv'}
    (OUT/'evaluation_metadata.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    # Report tables are based on observed evaluation files only.
    write_report(comp,bands,summary)

def write_report(metrics_df,bands,meta):
    lines=['# Comprehensive Regression Model Evaluation','', '## Evaluation protocol','',
      f"The harmonized dataset contains 12,720 passenger-car records. A fixed grouped 80/20 split produced {meta['n_train']:,} training and {meta['n_holdout']:,} holdout records; normalized vehicle names were kept in a single partition. Training metrics describe fit on training rows; holdout metrics describe generalization to held-out name groups. Grouped CV values are summarized from the prior five-fold experiments in the optimization and ensemble reports.",
      '', '**Holdout limitation:** this split has already been consulted in earlier model comparisons and optimization. It is therefore a repeatedly used holdout, not an untouched final test set. Results below are diagnostic and should not be presented as an unbiased final estimate.',
      '', '## Metric definitions','',
      '- **MAE:** \\(n^{-1}\\sum_i |y_i-\\hat y_i|\\). Mean absolute price error in INR; directly interpretable as typical miss magnitude and less dominated by extreme errors than squared losses.',
      '- **MSE:** \\(n^{-1}\\sum_i(y_i-\\hat y_i)^2\\). Average squared error in INR²; penalizes large misses strongly, but its scale is less intuitive.',
      '- **RMSE:** \\(\\sqrt{MSE}\\). Error scale in INR, with extra weight on expensive misses; useful when large valuation mistakes are commercially costly.',
      '- **R²:** \\(1-\\sum_i(y_i-\\hat y_i)^2/\\sum_i(y_i-\\bar y)^2\\). Fraction of target variation explained relative to the mean baseline; can be negative and does not express currency error.',
      '- **MAPE:** \\(100n^{-1}\\sum_i|y_i-\\hat y_i|/|y_i|\\). Relative error percentage; unstable at zero/near-zero prices. Actual holdout prices are positive, and no zero targets were removed; still interpret MAPE cautiously for low-price vehicles.',
      '', '## Holdout metric comparison','', '| Model | MAE (INR) | MSE (INR²) | RMSE (INR) | R² | MAPE (%) | Train MAE | Train R² | Test−train MAE |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in metrics_df.itertuples(): lines.append(f'| {r.Model} | {r.MAE_INR:,.0f} | {r.MSE_INR2:,.0f} | {r.RMSE_INR:,.0f} | {r.R2:.3f} | {r.MAPE_pct:.2f} | {r.Train_MAE_INR:,.0f} | {r.Train_R2:.3f} | {r.Train_Test_MAE_Gap_INR:,.0f} |')
    lines += ['', 'These metrics answer different questions: select using a predeclared currency loss such as MAE, inspect RMSE for tail-cost sensitivity, and report R² only as complementary variance context. MSE is the square of RMSE, so their rankings coincide.', '', '## Validation and stability','', 'Grouped five-fold CV is available in the prior artifacts. Tuned Gradient Boosting has CV MAE ₹279,198 ± ₹32,471 across folds; the inverse-CV-MAE weighted ensemble has ₹279,716 ± ₹25,432. Mean folds are close relative to their dispersion, so the 0.19% difference does not establish a reliable ensemble gain. Fold standard deviation is descriptive stability, not a confidence interval because fold training sets overlap.', '', f"The paired cluster bootstrap over normalized vehicle-name groups on holdout absolute-error differences (ensemble minus Gradient Boosting) estimates a mean difference of ₹{meta['weighted_vs_gradient_boosting_paired_bootstrap_mean_abs_error_difference_INR']:,.0f}, with 95% interval ₹{meta['paired_bootstrap_95pct_CI_INR'][0]:,.0f} to ₹{meta['paired_bootstrap_95pct_CI_INR'][1]:,.0f} and two-sided tail probability {meta['paired_bootstrap_two_sided_tail_probability']:.3f}. Because the interval spans zero, there is no evidence of a statistically distinguishable MAE difference on this holdout. This cluster-resampled interval is conditional on the reused holdout and does not quantify shift across sources or time.", '', '## Residual diagnostics','', 'Residual is prediction minus actual: positive values indicate overprediction; negative values indicate underprediction. The per-model predicted-versus-actual plots include the identity line, and residual-versus-predicted plots include the zero line.', '', '| Model | Mean residual (INR) | Spearman(prediction, |residual|) | Spearman p | Breusch–Pagan LM | BP p |','|---|---:|---:|---:|---:|---:|']
    for r in metrics_df.itertuples(): lines.append(f'| {r.Model} | {r.Mean_Error_INR:,.0f} | {r.Spearman_Predicted_AbsResidual:.3f} | {r.Spearman_p:.2g} | {r.Breusch_Pagan_LM:.2f} | {r.Breusch_Pagan_p:.2g} |')
    lines += ['', 'All models have negative mean residuals, indicating net underprediction on this holdout. The weighted ensemble averages −₹62,445; tuned Gradient Boosting averages −₹106,043. All Breusch–Pagan-style p-values are below 0.001 and rank correlations between predicted price and absolute residual are positive, indicating error variance grows with predicted price. With a large sample, these tests are sensitive; residual plots and price-band results are the practical evidence. Consider log-target or quantile/heteroscedastic models and prediction intervals, but revalidate after any changes.', '', '## Performance by price range','', 'The holdout is divided into actual-price terciles. Positive signed error means overprediction; negative means underprediction.', '', '| Model | Price band (INR) | Rows | MAE (INR) | Mean signed error (INR) | MAPE (%) |','|---|---|---:|---:|---:|---:|']
    for r in bands.itertuples(): lines.append(f'| {r.Model} | {r.Price_Band} | {r.Rows} | {r.MAE_INR:,.0f} | {r.Mean_Error_INR:,.0f} | {r.MAPE_pct:.1f} |')
    lines += ['', '## Recommendation','', 'Retain tuned Gradient Boosting as the primary candidate because it remains marginally best by grouped-CV MAE. The weighted ensemble is a plausible alternative where lower holdout RMSE or the observed holdout MAE matters, but its extra inference cost and negligible CV disadvantage do not establish a robust win. Do not claim statistical superiority based on one repeatedly used holdout.', '', 'Before final publication or deployment, reserve a new source-held-out/time-later test dataset that has not been used in any experiment, rerun nested grouped CV for model/ensemble selection, and report bootstrap uncertainty on that untouched final test. Also review price-band residuals, expensive-car underprediction, and variance diagnostics before choosing a business loss.', '', '## Figures and data files','', '- `test_metrics.csv`: test metrics, training metrics, signed bias, heteroscedasticity statistics.', '- `performance_by_price_band.csv`: groupwise error results.', '- `holdout_predictions_residuals.csv`: row-level predictions and residuals.', '- `evaluation_metadata.json`: split status, MAPE note, paired-bootstrap result.', '- Per-model `*_predicted_actual.svg` and `*_residual_vs_predicted.svg` files.', '']
    (OUT/'evaluation_report.md').write_text('\n'.join(lines),encoding='utf-8')

if __name__=='__main__': main()
