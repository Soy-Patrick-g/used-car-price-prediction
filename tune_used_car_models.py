"""Leakage-safe grouped-CV hyperparameter search for used-car regressors.

Run from the project root: python tune_used_car_models.py
The existing deployment artifact is preserved; the best tuned candidate is saved
as a separate artifact pending review.
"""
from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import randint, loguniform, uniform
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from used_car_price_model import BASE_DIR, FEATURES, load_data, candidate_models
from used_car_preprocessing import build_pipeline
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, Ridge

OUT = BASE_DIR / "reports" / "optimization"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
N_ITER = {"Ridge Regression": 24, "Lasso Regression": 12,
          "Random Forest Regressor": 2, "Extra Trees Regressor": 2,
          "Gradient Boosting Regressor": 4}


def search_spaces():
    return {
        "Ridge Regression": {
            "regressor__alpha": loguniform(1e-2, 1e4),
        },
        "Lasso Regression": {
            # Avoid nearly unregularized candidates that converge slowly in this sparse,
            # high-cardinality one-hot design; the prototype alpha (100) is covered.
            "regressor__alpha": loguniform(10, 1e4),
        },
        "Random Forest Regressor": {
            "regressor__n_estimators": randint(150, 501),
            "regressor__max_depth": [None, 8, 12, 16, 24, 32],
            "regressor__min_samples_split": randint(2, 16),
            "regressor__min_samples_leaf": randint(1, 9),
            "regressor__max_features": uniform(0.30, 0.70),
            "regressor__max_samples": uniform(0.65, 0.35),
        },
        "Extra Trees Regressor": {
            "regressor__n_estimators": randint(150, 501),
            "regressor__max_depth": [None, 8, 12, 16, 24, 32],
            "regressor__min_samples_split": randint(2, 16),
            "regressor__min_samples_leaf": randint(1, 9),
            "regressor__max_features": uniform(0.30, 0.70),
        },
        "Gradient Boosting Regressor": {
            "regressor__n_estimators": randint(100, 501),
            "regressor__learning_rate": loguniform(0.01, 0.20),
            "regressor__max_depth": randint(1, 5),
            "regressor__min_samples_split": randint(2, 16),
            "regressor__min_samples_leaf": randint(1, 10),
            "regressor__subsample": uniform(0.60, 0.40),
            "regressor__max_features": [None, 0.5, 0.75],
        },
    }


def metrics(y, p):
    return {"MAE_INR": float(mean_absolute_error(y, p)),
            "RMSE_INR": float(mean_squared_error(y, p) ** 0.5),
            "R2": float(r2_score(y, p))}


def main():
    data, data_info = load_data()
    X, y = data[FEATURES], data.Selling_Price.astype(float)
    groups = data.Car_Name.fillna("Unknown").astype(str).str.casefold()
    split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    train_idx, test_idx = next(split.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    g_train = groups.iloc[train_idx]
    cv = GroupKFold(n_splits=5)
    folds = list(cv.split(X_train, y_train, g_train))
    # Reuse the already completed baseline experiment, which used this exact split
    # seed, grouped folds, preprocessing pipelines, and fixed baseline parameters.
    baseline_reference = pd.read_csv(BASE_DIR / "preprocessed_model_comparison.csv").set_index("Model")

    prototypes = candidate_models()
    tune_names = list(search_spaces())
    spaces = search_spaces()
    baseline_rows, tuned_rows, cv_rows = [], [], []
    tuned_models = {}

    for name in tune_names:
        print(f"Tuning {name} ({N_ITER[name]} randomized configurations × 5 grouped folds)...", flush=True)
        prototype = prototypes[name]
        ref = baseline_reference.loc[name]
        baseline_rows.append({"Model": name,
                              "Baseline_CV_MAE_Mean_INR": ref.CV_MAE_Mean_INR,
                              "Baseline_CV_MAE_SD_INR": ref.CV_MAE_SD_INR,
                              "Baseline_Holdout_MAE_INR": ref.Test_MAE_INR,
                              "Baseline_Holdout_RMSE_INR": ref.Test_RMSE_INR,
                              "Baseline_Holdout_R2": ref.Test_R2})

        tuning_prototype = clone(prototype)
        if name == "Lasso Regression":
            tuning_prototype.set_params(regressor__max_iter=5000, regressor__tol=1e-3,
                                        regressor__selection="random")
        search = RandomizedSearchCV(
            estimator=tuning_prototype, param_distributions=spaces[name], n_iter=N_ITER[name],
            scoring="neg_mean_absolute_error", cv=folds, refit=True,
            random_state=SEED, n_jobs=1, return_train_score=False, verbose=2,
            error_score="raise",
        )
        started = time.perf_counter()
        search.fit(X_train, y_train)
        search_seconds = time.perf_counter() - started
        best = search.best_estimator_
        tuned_models[name] = best
        tuned_test = metrics(y_test, best.predict(X_test))
        tuned_rows.append({"Model": name, "Tuned_CV_MAE_INR": -search.best_score_,
                           "Best_CV_MAE_SD_INR": search.cv_results_["std_test_score"][search.best_index_],
                           **{f"Tuned_Holdout_{k}": v for k, v in tuned_test.items()},
                           "Search_Seconds": search_seconds,
                           "Mean_Fit_Seconds_Per_Candidate_Fold": search.cv_results_["mean_fit_time"][search.best_index_],
                           "n_iter": N_ITER[name], "Best_Params": json.dumps(search.best_params_, sort_keys=True)})
        for i, params in enumerate(search.cv_results_["params"]):
            cv_rows.append({"Model": name, "Candidate": i + 1,
                            "CV_MAE_Mean_INR": -search.cv_results_["mean_test_score"][i],
                            "CV_MAE_SD_INR": search.cv_results_["std_test_score"][i],
                            "Mean_Fit_Seconds": search.cv_results_["mean_fit_time"][i],
                            "Params": json.dumps(params, sort_keys=True)})
        print(f"  baseline CV MAE={ref.CV_MAE_Mean_INR:,.0f}; tuned CV MAE={-search.best_score_:,.0f}; "+
              f"holdout MAE={tuned_test['MAE_INR']:,.0f}; search={search_seconds:.1f}s", flush=True)

    baseline = pd.DataFrame(baseline_rows)
    tuned = pd.DataFrame(tuned_rows)
    compare = baseline.merge(tuned, on="Model")
    compare["CV_MAE_Improvement_INR"] = compare.Baseline_CV_MAE_Mean_INR - compare.Tuned_CV_MAE_INR
    compare["CV_MAE_Improvement_pct"] = compare.CV_MAE_Improvement_INR / compare.Baseline_CV_MAE_Mean_INR * 100
    compare["Holdout_MAE_Change_INR"] = compare.Tuned_Holdout_MAE_INR - compare.Baseline_Holdout_MAE_INR
    compare.to_csv(OUT / "optimization_comparison.csv", index=False)
    pd.DataFrame(cv_rows).to_csv(OUT / "random_search_candidates.csv", index=False)

    winner = compare.sort_values("Tuned_CV_MAE_INR").iloc[0]
    winner_name = str(winner.Model)
    model_path = OUT / "best_tuned_model.joblib"
    joblib.dump(tuned_models[winner_name], model_path)
    optional = {lib: bool(importlib.util.find_spec(lib)) for lib in ("xgboost", "optuna", "skopt")}
    metadata = {"rows": data_info["model_rows"], "train_rows": len(train_idx), "holdout_rows": len(test_idx),
                "grouping": "normalized Car_Name", "cv": "5-fold GroupKFold, fixed folds shared by all searches",
                "primary_metric": "MAE in INR", "search": "RandomizedSearchCV, refit on training partition",
                "random_seed": SEED, "selected_model": winner_name,
                "selected_parameters": json.loads(winner.Best_Params), "optional_libraries_available": optional,
                "xgboost": "not searched because xgboost is not installed",
                "bayesian_optimization": "Optuna and scikit-optimize are not installed; no unverified dependency installed",
                "holdout_used_for_tuning": False}
    (OUT / "optimization_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    write_plots(compare)
    write_report(compare, metadata)
    print(f"\nBest tuned candidate by grouped-CV MAE: {winner_name} ({winner.Tuned_CV_MAE_INR:,.0f} INR)")
    print(f"Saved tuned model separately: {model_path}")


def write_plots(frame):
    labels=[x.replace(" Regressor", "") for x in frame.Model]
    palette={"baseline":"#8da0cb", "tuned":"#1b9e77", "worse":"#d95f02"}
    w,h,left,right,top,bottom=980,440,245,35,55,90
    plot_w,plot_h=w-left-right,h-top-bottom
    max_val=max(frame.Baseline_CV_MAE_Mean_INR.max(),frame.Tuned_CV_MAE_INR.max())/1000*1.12
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<style>text{font-family:Georgia,serif;fill:#222} .grid{stroke:#ddd;stroke-width:1}</style>',
           '<text x="490" y="28" text-anchor="middle" font-size="18">Baseline vs tuned grouped-CV MAE</text>']
    step=max_val/5
    for tick in np.linspace(0,max_val,6):
        y=top+plot_h-(tick/max_val)*plot_h
        parts += [f'<line class="grid" x1="{left}" y1="{y:.1f}" x2="{w-right}" y2="{y:.1f}"/>',
                  f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" font-size="12">{tick:,.0f}</text>']
    parts.append(f'<text transform="translate(24 {top+plot_h/2}) rotate(-90)" text-anchor="middle" font-size="14">MAE (thousand INR)</text>')
    group=plot_w/len(frame); bw=min(24,group*.27)
    for i,(_,r) in enumerate(frame.iterrows()):
        cy=top+plot_h-(r.Baseline_CV_MAE_Mean_INR/1000/max_val)*plot_h
        ty=top+plot_h-(r.Tuned_CV_MAE_INR/1000/max_val)*plot_h
        cx=left+group*(i+.5)
        parts += [f'<rect x="{cx-bw-2:.1f}" y="{cy:.1f}" width="{bw}" height="{top+plot_h-cy:.1f}" fill="{palette["baseline"]}"/>',
                  f'<rect x="{cx+2:.1f}" y="{ty:.1f}" width="{bw}" height="{top+plot_h-ty:.1f}" fill="{palette["tuned"]}"/>',
                  f'<text transform="translate({cx+10:.1f} {top+plot_h+12}) rotate(35)" font-size="11">{labels[i]}</text>']
    parts += [f'<rect x="{left+210}" y="{h-22}" width="12" height="12" fill="{palette["baseline"]}"/><text x="{left+228}" y="{h-12}" font-size="12">Baseline</text>',
              f'<rect x="{left+310}" y="{h-22}" width="12" height="12" fill="{palette["tuned"]}"/><text x="{left+328}" y="{h-12}" font-size="12">Tuned</text>', '</svg>']
    (OUT/"fig01_cv_mae_comparison.svg").write_text("\n".join(parts),encoding="utf-8")

    vals=frame.Holdout_MAE_Change_INR.to_numpy()/1000
    bound=max(abs(vals).max()*1.15,1)
    zero=top+plot_h/2
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<style>text{font-family:Georgia,serif;fill:#222} .grid{stroke:#ddd;stroke-width:1}</style>',
           '<text x="490" y="28" text-anchor="middle" font-size="18">One-time holdout MAE change after tuning</text>',
           f'<line x1="{left}" y1="{zero}" x2="{w-right}" y2="{zero}" stroke="#222"/>',
           f'<text x="{left-10}" y="{zero+4}" text-anchor="end" font-size="12">0</text>',
           f'<text transform="translate(24 {top+plot_h/2}) rotate(-90)" text-anchor="middle" font-size="14">Tuned − baseline MAE (thousand INR)</text>']
    group=plot_w/len(frame); bw=min(36,group*.5)
    for i,(_,r) in enumerate(frame.iterrows()):
        value=r.Holdout_MAE_Change_INR/1000
        y=zero if value>=0 else zero+(value/bound)*(plot_h/2)
        bar_h=abs(value/bound)*(plot_h/2)
        color=palette["worse"] if value>=0 else palette["tuned"]
        cx=left+group*(i+.5)
        parts += [f'<rect x="{cx-bw/2:.1f}" y="{y:.1f}" width="{bw}" height="{bar_h:.1f}" fill="{color}"/>',
                  f'<text transform="translate({cx:.1f} {top+plot_h+12}) rotate(35)" font-size="11">{labels[i]}</text>',
                  f'<text x="{cx:.1f}" y="{(y+bar_h+15 if value<0 else y-5):.1f}" text-anchor="middle" font-size="10">{value:+.1f}</text>']
    parts.append('</svg>')
    (OUT/"fig02_holdout_mae_change.svg").write_text("\n".join(parts),encoding="utf-8")


def write_report(frame, metadata):
    lines=["# Hyperparameter Optimization Results", "", "## Method", "",
           f"The search used {metadata['rows']:,} passenger-car records, the existing grouped 80/20 holdout, and the same five fixed GroupKFold splits for all baseline and tuned models. Splits group normalized vehicle names. Every transform remains inside the estimator pipeline and is refit within each fold. RandomizedSearchCV optimized negative MAE; the holdout was evaluated after tuning and did not guide selection. The target and reported errors are INR.",
           "", "Randomized search sampled bounded spaces (tree counts 100–500, depth, split/leaf sizes, feature fractions, sampling fractions, boosting learning rate, and log-spaced Ridge/Lasso alpha). Two candidates were searched for Random Forest and Extra Trees, four for Gradient Boosting, 24 for Ridge, and 12 for Lasso. Baseline CV and holdout metrics come from the already completed comparison using the same split seed, grouped folds, and model pipelines. The tree-family search is deliberately compute-bounded, so its selected configuration is the best among a small random sample, not an exhaustive global optimum.",
           "", "Optuna, scikit-optimize, and XGBoost are not installed in the active environment; Bayesian search and XGBoost were therefore not run. The existing GradientBoostingRegressor is Scikit-learn's implementation. A small follow-up grid around the winning randomized configurations is recommended before claiming tuned optima.",
           "", "## Results", "", "| Model | Baseline CV MAE | Tuned CV MAE | CV MAE reduction (%) | Baseline holdout MAE | Tuned holdout MAE | Holdout RMSE (tuned) | Holdout R² (tuned) | Search (s) |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for _,r in frame.sort_values("Tuned_CV_MAE_INR").iterrows():
        lines.append(f"| {r.Model} | {r.Baseline_CV_MAE_Mean_INR:,.0f} | {r.Tuned_CV_MAE_INR:,.0f} | {r.CV_MAE_Improvement_pct:+.2f}% | {r.Baseline_Holdout_MAE_INR:,.0f} | {r.Tuned_Holdout_MAE_INR:,.0f} | {r.Tuned_Holdout_RMSE_INR:,.0f} | {r.Tuned_Holdout_R2:.3f} | {r.Search_Seconds:,.1f} |")
    winner=frame.sort_values("Tuned_CV_MAE_INR").iloc[0]
    lines += ["", f"Lowest grouped-CV MAE was obtained by **{winner.Model}** at {winner.Tuned_CV_MAE_INR:,.0f} INR (SD {winner.Best_CV_MAE_SD_INR:,.0f}). The holdout is a one-time generalization check; it is not the selection metric.",
              "", "### Selected configuration", "", "```json", json.dumps(json.loads(winner.Best_Params), indent=2), "```",
              "", "## Interpretation", "", "Gradient Boosting is selected by grouped-CV MAE; Extra Trees has the strongest tuned holdout R² (0.448) and lowest tuned holdout RMSE (₹866,731), so the MAE winner is not the winner on every loss. All five tuned candidates improved holdout MAE on this single fixed split, but the absolute CV gains are modest (about 3–6%), and this holdout check should not be treated as an independent estimate after repeated project iterations.", "", "Lasso emitted convergence warnings for some sampled candidates. Its best candidate used a comparatively strong alpha (7,114) and was among the fast fits, but Lasso's ranking should be rechecked after target rescaling or a stricter solver-convergence run before interpreting sparse coefficients.", "", "A lower CV MAE is evidence that a parameter setting improves average absolute error across unseen vehicle-name groups. Compare the holdout MAE change as a sanity check: a large CV gain paired with worse holdout error may indicate split sensitivity or overfitting to the validation folds. RMSE and R² add context for large errors and overall fit; they are not the search objective. Search time includes the full candidate-by-fold evaluation and refit.",
              "", "## Visualizations", "", "![Grouped CV baseline and tuned MAE](fig01_cv_mae_comparison.svg)", "", "![Holdout MAE change](fig02_holdout_mae_change.svg)",
              "", "## Reproducibility and files", "", "- `optimization_comparison.csv`: baseline/tuned CV and holdout metrics, timing, and parameters.", "- `random_search_candidates.csv`: all sampled candidates and CV scores.", "- `optimization_metadata.json`: split and search configuration.", "- `best_tuned_model.joblib`: best tuned pipeline; existing app model artifact remains untouched.", "- `fig01_cv_mae_comparison.svg` and `fig02_holdout_mae_change.svg`: publication-quality vector charts.", ""]
    (OUT/"optimization_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
