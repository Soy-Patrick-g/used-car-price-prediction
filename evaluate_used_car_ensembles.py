"""Group-aware evaluation of ensemble and hybrid used-car regressors.

Stacking meta-features are generated with inner GroupKFold only from each
outer-training partition. No holdout predictions inform weights or fitting.
Run: python evaluate_used_car_ensembles.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import BaggingRegressor, ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, ParameterGrid
from sklearn.tree import DecisionTreeRegressor

from used_car_price_model import BASE_DIR, FEATURES, load_data
from used_car_preprocessing import build_pipeline
from ensemble_model import FixedWeightedRegressor

OUT = BASE_DIR / "reports" / "ensembles"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42


def read_selected_configs():
    candidates = pd.read_csv(BASE_DIR/"reports"/"optimization"/"random_search_candidates.csv")
    chosen = {}
    for name in ["Gradient Boosting Regressor", "Extra Trees Regressor", "Random Forest Regressor", "Ridge Regression"]:
        best = candidates[candidates.Model.eq(name)].sort_values("CV_MAE_Mean_INR").iloc[0]
        params = json.loads(best.Params)
        chosen[name] = {key.removeprefix("regressor__"): value for key,value in params.items()}
    return chosen


def get_individual_models(config):
    return {
        "Gradient Boosting Regressor": build_pipeline(GradientBoostingRegressor(
            loss="huber", random_state=SEED, **config["Gradient Boosting Regressor"]), model_family="tree", force_dense=True),
        "Extra Trees Regressor": build_pipeline(ExtraTreesRegressor(
            random_state=SEED, n_jobs=1, **config["Extra Trees Regressor"]), model_family="tree"),
        "Random Forest Regressor": build_pipeline(RandomForestRegressor(
            random_state=SEED, n_jobs=1, **config["Random Forest Regressor"]), model_family="tree"),
        "Ridge Regression": build_pipeline(Ridge(**config["Ridge Regression"]), model_family="linear"),
    }


def mae(y, p): return float(mean_absolute_error(y,p))
def metric_dict(y,p):
    return {"MAE_INR":mae(y,p), "RMSE_INR":float(mean_squared_error(y,p)**0.5), "R2":float(r2_score(y,p))}


def run_bagging_search(X, y, groups, folds):
    base = build_pipeline(BaggingRegressor(
        estimator=DecisionTreeRegressor(random_state=SEED), random_state=SEED,
        n_jobs=1, bootstrap=True), model_family="tree")
    # Compact, predeclared grid: sample count, bootstrap fraction and tree complexity.
    configs = list(ParameterGrid({
        "regressor__n_estimators":[40,80],
        "regressor__max_samples":[0.70,0.90],
        "regressor__estimator__max_depth":[12],
        "regressor__estimator__min_samples_leaf":[3],
    }))
    rows=[]; best_model=None; best_score=np.inf; best_params=None
    start=time.perf_counter()
    for n,params in enumerate(configs,1):
        scores=[]
        for fit_idx,val_idx in folds:
            model=clone(base).set_params(**params)
            model.fit(X.iloc[fit_idx],y.iloc[fit_idx])
            scores.append(mae(y.iloc[val_idx],model.predict(X.iloc[val_idx])))
        score=float(np.mean(scores))
        rows.append({"Candidate":n,"CV_MAE_Mean_INR":score,"CV_MAE_SD_INR":float(np.std(scores,ddof=1)),"Params":json.dumps(params,sort_keys=True)})
        if score<best_score:
            best_score,best_params=score,params
        print(f"  bagging grid {n}/{len(configs)} CV MAE={score:,.0f}",flush=True)
    elapsed=time.perf_counter()-start
    best_model=clone(base).set_params(**best_params)
    return best_model,best_params,pd.DataFrame(rows),elapsed


def grouped_oof(model, X, y, groups, n_splits):
    """OOF predictions whose validation groups are absent from each fit."""
    pred=np.full(len(X),np.nan,dtype=float)
    splitter=GroupKFold(n_splits=n_splits)
    for fit_idx,val_idx in splitter.split(X,y,groups):
        fitted=clone(model).fit(X.iloc[fit_idx],y.iloc[fit_idx])
        pred[val_idx]=fitted.predict(X.iloc[val_idx])
    if np.isnan(pred).any(): raise RuntimeError("Incomplete grouped OOF predictions")
    return pred


def main():
    data,_=load_data()
    X,y=data[FEATURES],data.Selling_Price.astype(float)
    groups=data.Car_Name.fillna("Unknown").astype(str).str.casefold()
    split=GroupShuffleSplit(n_splits=1,test_size=.20,random_state=SEED)
    tr,te=next(split.split(X,y,groups))
    Xtr,Xte=X.iloc[tr],X.iloc[te]; ytr,yte=y.iloc[tr],y.iloc[te]; gtr=groups.iloc[tr]
    cv=GroupKFold(n_splits=5); outer_folds=list(cv.split(Xtr,ytr,gtr))
    config=read_selected_configs(); models=get_individual_models(config)
    names=list(models)
    optimized_metrics=pd.read_csv(BASE_DIR/"reports"/"optimization"/"optimization_comparison.csv").set_index("Model")
    # Inverse grouped-CV MAE weights, locked before any holdout prediction.
    weighted_names=["Gradient Boosting Regressor","Extra Trees Regressor","Random Forest Regressor"]
    raw=np.array([1/optimized_metrics.loc[n,"Tuned_CV_MAE_INR"] for n in weighted_names])
    weighted=raw/raw.sum()
    hybrid_names=["Ridge Regression","Gradient Boosting Regressor"]
    raw_h=np.array([1/optimized_metrics.loc[n,"Tuned_CV_MAE_INR"] for n in hybrid_names]); hybrid_w=raw_h/raw_h.sum()

    cv_pred={name:np.full(len(Xtr),np.nan) for name in names}
    fit_times={name:0.0 for name in names}
    fold_records=[]
    print("Evaluating optimized individual models on the common grouped folds...",flush=True)
    for fold_no,(fit_idx,val_idx) in enumerate(outer_folds,1):
        for name,prototype in models.items():
            started=time.perf_counter(); model=clone(prototype).fit(Xtr.iloc[fit_idx],ytr.iloc[fit_idx]); fit_times[name]+=time.perf_counter()-started
            cv_pred[name][val_idx]=model.predict(Xtr.iloc[val_idx])
        fold_records.append({"Fold":fold_no,"Train_Rows":len(fit_idx),"Validation_Rows":len(val_idx),
                            "Validation_Groups":int(gtr.iloc[val_idx].nunique())})
        print(f"  completed common fold {fold_no}/5",flush=True)

    # Tune compact bagging grid on precisely the outer folds used for comparison.
    print("Tuning BaggingRegressor using the same grouped folds...",flush=True)
    bag_model,bag_params,bag_grid,bag_seconds=run_bagging_search(Xtr,ytr,gtr,outer_folds)
    bag_pred=np.full(len(Xtr),np.nan)
    bag_fold_seconds=0.0
    for fit_idx,val_idx in outer_folds:
        t=time.perf_counter(); fitted=clone(bag_model).fit(Xtr.iloc[fit_idx],ytr.iloc[fit_idx]); bag_fold_seconds+=time.perf_counter()-t
        bag_pred[val_idx]=fitted.predict(Xtr.iloc[val_idx])

    # Manually grouped stacked generalization. For each outer fold, meta-training
    # predictions are generated only within its training partition (3 inner folds).
    stack_bases={"Ridge":models["Ridge Regression"],"GradientBoosting":models["Gradient Boosting Regressor"]}
    stack_pred=np.full(len(Xtr),np.nan); stack_seconds=0.0
    stack_eval_start=time.perf_counter()
    print("Building leakage-safe nested grouped OOF stacking predictions...",flush=True)
    for outer_no,(fit_idx,val_idx) in enumerate(outer_folds,1):
        xa,ya,ga=Xtr.iloc[fit_idx],ytr.iloc[fit_idx],gtr.iloc[fit_idx]
        inner_cv=GroupKFold(n_splits=3)
        meta_features=[]
        for base_name,base in stack_bases.items():
            meta_features.append(grouped_oof(base,xa,ya,ga,n_splits=3))
        meta_X=np.column_stack(meta_features)
        meta=Ridge(alpha=10.0).fit(meta_X,ya)
        val_base=[]
        for base in stack_bases.values():
            t=time.perf_counter(); fitted=clone(base).fit(xa,ya); stack_seconds+=time.perf_counter()-t
            val_base.append(fitted.predict(Xtr.iloc[val_idx]))
        stack_pred[val_idx]=meta.predict(np.column_stack(val_base))
        print(f"  completed nested stack fold {outer_no}/5",flush=True)
    stack_eval_seconds=time.perf_counter()-stack_eval_start

    # All ensemble outputs use predictions generated without the corresponding
    # row/group in the fitting data. Weights were fixed from prior grouped CV.
    cv_ensembles={
        "Voting Regressor (equal weights)":np.mean(np.column_stack([cv_pred[n] for n in weighted_names]),axis=1),
        "Weighted Ensemble (inverse-CV-MAE)":np.average(np.column_stack([cv_pred[n] for n in weighted_names]),axis=1,weights=weighted),
        "Hybrid (Ridge + Gradient Boosting)":np.average(np.column_stack([cv_pred[n] for n in hybrid_names]),axis=1,weights=hybrid_w),
        "Bagging Regressor":bag_pred,
        "Stacking (Ridge meta-regressor)":stack_pred,
    }
    all_cv={**cv_pred,**cv_ensembles}
    rows=[]; fitted_full={}
    print("Fitting final train-partition models for one-time holdout evaluation...",flush=True)
    for name,pred in all_cv.items():
        if np.isnan(pred).any(): raise RuntimeError(f"Incomplete OOF values for {name}")
        scores=metric_dict(ytr,pred)
        fold_maes=[]
        for _,vi in outer_folds: fold_maes.append(mae(ytr.iloc[vi],pred[vi]))
        rows.append({"Model":name,"CV_MAE_Mean_INR":float(np.mean(fold_maes)),"CV_MAE_SD_INR":float(np.std(fold_maes,ddof=1)),"CV_RMSE_Pooled_INR":scores["RMSE_INR"],"CV_R2_Pooled":scores["R2"]})

    # Refit individual estimators, plus bagging, then score the sealed holdout.
    test_predictions={}
    final_fit_seconds={}
    for name,prototype in models.items():
        t=time.perf_counter(); fitted=clone(prototype).fit(Xtr,ytr); final_fit_seconds[name]=time.perf_counter()-t
        test_predictions[name]=fitted.predict(Xte); fitted_full[name]=fitted
    bag_t=time.perf_counter(); bag_final=clone(bag_model).fit(Xtr,ytr); final_fit_seconds["Bagging Regressor"]=time.perf_counter()-bag_t
    test_predictions["Bagging Regressor"]=bag_final.predict(Xte); fitted_full["Bagging Regressor"]=bag_final

    # Final stack meta training uses group-aware OOF predictions across training rows.
    final_stack_training_start=time.perf_counter()
    stack_meta_train=np.column_stack([grouped_oof(m,Xtr,ytr,gtr,n_splits=5) for m in stack_bases.values()])
    stack_meta=Ridge(alpha=10.0).fit(stack_meta_train,ytr)
    stack_final_bases=[]
    for key,base in stack_bases.items():
        t=time.perf_counter(); fitted=clone(base).fit(Xtr,ytr); final_fit_seconds[f"Stack base {key}"]=time.perf_counter()-t
        stack_final_bases.append(fitted)
    test_predictions["Stacking (Ridge meta-regressor)"]=stack_meta.predict(np.column_stack([m.predict(Xte) for m in stack_final_bases]))
    fitted_full["Stacking (Ridge meta-regressor)"]={"meta":stack_meta,"bases":stack_final_bases}
    final_fit_seconds["Stacking (Ridge meta-regressor)"]=time.perf_counter()-final_stack_training_start

    for name in list(models)+["Bagging Regressor"]:
        test_predictions[name]=test_predictions[name]
    test_predictions["Voting Regressor (equal weights)"]=np.mean(np.column_stack([test_predictions[n] for n in weighted_names]),axis=1)
    test_predictions["Weighted Ensemble (inverse-CV-MAE)"]=np.average(np.column_stack([test_predictions[n] for n in weighted_names]),axis=1,weights=weighted)
    test_predictions["Hybrid (Ridge + Gradient Boosting)"]=np.average(np.column_stack([test_predictions[n] for n in hybrid_names]),axis=1,weights=hybrid_w)

    final_fit_seconds["Voting Regressor (equal weights)"]=sum(final_fit_seconds[n] for n in weighted_names)
    final_fit_seconds["Weighted Ensemble (inverse-CV-MAE)"]=sum(final_fit_seconds[n] for n in weighted_names)
    final_fit_seconds["Hybrid (Ridge + Gradient Boosting)"]=sum(final_fit_seconds[n] for n in hybrid_names)
    final_mae={name:mae(yte,p) for name,p in test_predictions.items()}
    for row in rows:
        name=row["Model"]
        row.update({"Holdout_MAE_INR":final_mae[name],**{f"Holdout_{k}":v for k,v in metric_dict(yte,test_predictions[name]).items()}})
        row["Final_Training_Seconds"]=float(final_fit_seconds.get(name,fit_times.get(name,0)))
        row["Prediction_ms_per_row"]=0.0
    # Time full-holdout batch prediction for each standalone/stacked fitted model.
    predict_ms={}
    for name in test_predictions:
        elapsed=[]
        for _ in range(3):
            t=time.perf_counter()
            if name=="Stacking (Ridge meta-regressor)":
                pp=fitted_full[name]["meta"].predict(np.column_stack([m.predict(Xte) for m in fitted_full[name]["bases"]]))
            elif name.startswith("Voting") or name.startswith("Weighted") or name.startswith("Hybrid"):
                if name.startswith("Voting"): pp=np.mean(np.column_stack([fitted_full[n].predict(Xte) for n in weighted_names]),axis=1)
                elif name.startswith("Weighted"): pp=np.average(np.column_stack([fitted_full[n].predict(Xte) for n in weighted_names]),axis=1,weights=weighted)
                else: pp=np.average(np.column_stack([fitted_full[n].predict(Xte) for n in hybrid_names]),axis=1,weights=hybrid_w)
            else: pp=fitted_full[name].predict(Xte)
            elapsed.append(time.perf_counter()-t)
        predict_ms[name]=float(np.median(elapsed)/len(Xte)*1000)
    for row in rows:
        name=row["Model"]
        row["Prediction_ms_per_row"]=predict_ms[name]
        if name in models: row["CV_Evaluation_Seconds"]=fit_times[name]
        elif name=="Bagging Regressor": row["CV_Evaluation_Seconds"]=bag_seconds+bag_fold_seconds
        elif name.startswith("Voting") or name.startswith("Weighted"): row["CV_Evaluation_Seconds"]=sum(fit_times[n] for n in weighted_names)
        elif name.startswith("Hybrid"): row["CV_Evaluation_Seconds"]=sum(fit_times[n] for n in hybrid_names)
        elif name.startswith("Stacking"): row["CV_Evaluation_Seconds"]=stack_eval_seconds

    result=pd.DataFrame(rows).sort_values("CV_MAE_Mean_INR").reset_index(drop=True)
    result.insert(0,"CV_Rank",np.arange(1,len(result)+1))
    result.to_csv(OUT/"ensemble_comparison.csv",index=False)
    bag_grid.to_csv(OUT/"bagging_grid_scores.csv",index=False)
    pd.DataFrame(fold_records).to_csv(OUT/"grouped_cv_folds.csv",index=False)
    best_name=str(result.iloc[0].Model)
    # Save strongest ensemble only (no deployment replacement).
    ensemble_rows=result[result.Model.isin(list(cv_ensembles))]
    best_ensemble=str(ensemble_rows.iloc[0].Model)
    meta={"rows":len(data),"train_rows":len(Xtr),"holdout_rows":len(Xte),"split":"GroupShuffleSplit 80/20, seed 42, normalized Car_Name groups",
          "outer_cv":"5-fold GroupKFold", "stack_inner_cv":"3-fold GroupKFold within each outer training fold; final stack uses 5-fold grouped OOF on full training partition",
          "selection_metric":"Grouped CV MAE in INR", "test_used_for_weighting_or_selection":False,
          "individual_configs":config,"weighted_models":weighted_names,"weighted_coefficients":dict(zip(weighted_names,weighted.tolist())),
          "hybrid_models":hybrid_names,"hybrid_coefficients":dict(zip(hybrid_names,hybrid_w.tolist())),
          "bagging_best_parameters":bag_params,"bagging_search_seconds":bag_seconds,
          "best_overall_by_cv_mae":best_name,"best_ensemble_by_cv_mae":best_ensemble,
          "ensemble_model_file":"best_ensemble.joblib"}
    (OUT/"ensemble_metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    if best_ensemble=="Bagging Regressor": artifact=bag_final
    elif best_ensemble=="Stacking (Ridge meta-regressor)": artifact=fitted_full[best_ensemble]
    elif best_ensemble.startswith("Weighted"):
        artifact=FixedWeightedRegressor.from_fitted([(n,fitted_full[n]) for n in weighted_names],weighted)
    elif best_ensemble.startswith("Voting"):
        artifact=FixedWeightedRegressor.from_fitted([(n,fitted_full[n]) for n in weighted_names],np.repeat(1/len(weighted_names),len(weighted_names)))
    else:
        artifact=FixedWeightedRegressor.from_fitted([(n,fitted_full[n]) for n in hybrid_names],hybrid_w)
    joblib.dump(artifact,OUT/"best_ensemble.joblib")
    write_visuals(result)
    write_report(result,meta)
    print("\nResults by grouped CV MAE:")
    print(result[["CV_Rank","Model","CV_MAE_Mean_INR","Holdout_MAE_INR","Holdout_RMSE_INR","Holdout_R2","Final_Training_Seconds"]].to_string(index=False))
    print(f"\nBest overall: {best_name}; best ensemble: {best_ensemble}")


def write_visuals(df):
    rows=df.sort_values("CV_MAE_Mean_INR"); w,h,left,right,top,bottom=1020,540,320,30,55,45; ph=h-top-bottom
    vmax=float(rows.CV_MAE_Mean_INR.max()/1000*1.1); bar_h=min(25,ph/len(rows)*.62); gap=ph/len(rows)
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">','<rect width="100%" height="100%" fill="white"/>','<style>text{font-family:Georgia,serif;fill:#222}.grid{stroke:#ddd}</style>','<text x="660" y="28" text-anchor="middle" font-size="18">Grouped-CV and holdout MAE comparison</text>']
    for i,row in enumerate(rows.itertuples()):
        y=top+gap*(i+.5); width=(row.CV_MAE_Mean_INR/1000/vmax)*(w-left-right)
        color="#1b9e77" if "Regressor (" in row.Model or "Ensemble" in row.Model or "Hybrid" in row.Model or "Stacking" in row.Model or row.Model=="Bagging Regressor" else "#4c78a8"
        svg += [f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" font-size="11">{row.Model}</text>',
                f'<rect x="{left}" y="{y-bar_h/2:.1f}" width="{width:.1f}" height="{bar_h:.1f}" fill="{color}"/>',
                f'<text x="{left+width+5:.1f}" y="{y+4:.1f}" font-size="10">{row.CV_MAE_Mean_INR/1000:.1f}</text>']
        tw=(row.Holdout_MAE_INR/1000/vmax)*(w-left-right)
        svg.append(f'<line x1="{left+tw:.1f}" y1="{y-bar_h*.48:.1f}" x2="{left+tw:.1f}" y2="{y+bar_h*.48:.1f}" stroke="#d95f02" stroke-width="3"/>')
    svg+=['<rect x="{0}" y="{1}" width="12" height="12" fill="#4c78a8"/><text x="{2}" y="{3}" font-size="11">Individual CV MAE bar</text>'.format(left,h-19,left+17,h-9),
          '<line x1="650" y1="{0}" x2="650" y2="{0}" stroke="#d95f02" stroke-width="3"/><text x="658" y="{1}" font-size="11">Holdout MAE marker</text>'.format(h-13,h-9),'</svg>']
    (OUT/"fig01_ensemble_mae.svg").write_text("\n".join(svg),encoding="utf-8")


def write_report(df,meta):
    best_ens=df[df.Model.isin(["Voting Regressor (equal weights)","Weighted Ensemble (inverse-CV-MAE)","Hybrid (Ridge + Gradient Boosting)","Bagging Regressor","Stacking (Ridge meta-regressor)"])].sort_values("CV_MAE_Mean_INR").iloc[0]
    best_ind=df[df.Model.eq("Gradient Boosting Regressor")].iloc[0]
    lines=["# Ensemble and Hybrid Regression Evaluation","","## Methodology","",
           f"The evaluation uses {meta['train_rows']:,} training rows and a sealed {meta['holdout_rows']:,}-row holdout, grouped by normalized vehicle name with a fixed 80/20 GroupShuffleSplit. Five-fold GroupKFold on training data is shared by every individual and ensemble. All data-dependent preprocessing is inside each estimator pipeline.",
           "", "Optimized base configurations were taken from the prior grouped-CV randomized search. Equal voting averages Gradient Boosting, Extra Trees, and Random Forest. The weighted model uses inverse grouped-CV-MAE coefficients fixed from the earlier training-only validation results; holdout predictions never determine weights. The hybrid averages Ridge and Gradient Boosting with validation-derived coefficients.",
           "", "Stacking uses Ridge and Gradient Boosting as base learners. For each outer fold, its meta-training matrix is constructed from 3-fold GroupKFold predictions within that outer training partition, and the base models are refit on the outer training data to predict the outer validation fold. Final holdout stacking uses 5-fold grouped OOF predictions from the training partition only. Bagging wraps a decision tree in bootstrap aggregation; a compact four-setting grid selects estimators and sample fraction using the same grouped folds.",
           "", "## Results","","| Rank | Model | CV MAE (INR, mean ± SD) | Holdout MAE | Holdout RMSE | Holdout R² | CV fit/search (s) | Final fit (s) | Predict (ms/row) |","|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in df.itertuples(): lines.append(f"| {r.CV_Rank} | {r.Model} | {r.CV_MAE_Mean_INR:,.0f} ± {r.CV_MAE_SD_INR:,.0f} | {r.Holdout_MAE_INR:,.0f} | {r.Holdout_RMSE_INR:,.0f} | {r.Holdout_R2:.3f} | {r.CV_Evaluation_Seconds:.1f} | {r.Final_Training_Seconds:.2f} | {r.Prediction_ms_per_row:.3f} |")
    lines += ["", f"Best individual: **Gradient Boosting**, CV MAE ₹{best_ind.CV_MAE_Mean_INR:,.0f}. Best ensemble by CV MAE: **{best_ens.Model}**, CV MAE ₹{best_ens.CV_MAE_Mean_INR:,.0f}. Its CV change versus Gradient Boosting is {(best_ind.CV_MAE_Mean_INR-best_ens.CV_MAE_Mean_INR)/best_ind.CV_MAE_Mean_INR*100:+.2f}%. Compare the holdout MAE and uncertainty before adopting the ensemble.",
              "", "## Theoretical rationale and risk","", "- **Voting:** averages independent model predictions, reducing idiosyncratic errors when errors are imperfectly correlated; can underperform when a weaker model adds noise.", "- **Bagging:** trains trees on bootstrap samples and averages them, primarily reducing variance; it increases fit and storage cost and does not remove systematic bias.", "- **Boosting:** sequentially adds trees to correct residual structure; it can model nonlinear depreciation but may overfit if depth, rounds, or learning rate are poorly controlled. The tuned Gradient Boosting model is the boosting comparator.", "- **Stacking:** learns a meta-regressor from out-of-fold base predictions; nested group-aware OOF prevents leakage, though a small meta-feature table can still overfit and adds substantial training cost.", "- **Validation-weighted averaging:** weights are derived from prior grouped-CV MAE only; using the holdout to tune them would leak test information. Inverse-MAE weights are simple, stable, and not guaranteed optimal.", "- **Hybrid linear/nonlinear:** combines Ridge's smooth global trends with Gradient Boosting's nonlinear corrections; gains depend on residual complementarity.",
              "", "## Caveats", "", "The tree and linear hyperparameters were selected in a prior search on the same training CV regime, so this comparison is a development estimate rather than fully nested model-selection validation. Bagging's grid is intentionally small. Ensemble superiority requires a reproducible CV gain and no concerning holdout regression; a single split is not definitive. Source-held-out or temporal data would better estimate deployment performance.",
              "", "## Files", "", "- `ensemble_comparison.csv`: individual and ensemble CV/holdout metrics and timing.", "- `bagging_grid_scores.csv`: evaluated bagging configurations.", "- `ensemble_metadata.json`: split, OOF, weights, and selected configurations.", "- `best_ensemble.joblib`: separately saved best ensemble candidate; the app model is unchanged.", "- `fig01_ensemble_mae.svg`: vector comparison figure.", ""]
    (OUT/"ensemble_report.md").write_text("\n".join(lines),encoding="utf-8")


if __name__=="__main__": main()
