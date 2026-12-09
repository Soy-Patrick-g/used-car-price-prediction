"""Model explanations for tuned Gradient Boosting and Extra Trees pipelines."""
import json, time
from pathlib import Path
import joblib, numpy as np, pandas as pd
import shap
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance, partial_dependence
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
from scipy.stats import spearmanr
from used_car_price_model import BASE_DIR, FEATURES, load_data
from used_car_preprocessing import build_pipeline

OUT=BASE_DIR/'reports'/'explainability'; OUT.mkdir(parents=True,exist_ok=True)

def svg_bar(path,title,labels,values,xlabel):
    W,H,L,R,T,B=900,460,270,35,55,50; ph=H-T-B; vmax=max(abs(float(v)) for v in values) or 1; step=ph/len(values); bh=min(24,step*.62)
    s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">','<rect width="100%" height="100%" fill="white"/>','<style>text{font-family:Georgia,serif;fill:#222}</style>',f'<text x="{W/2}" y="28" text-anchor="middle" font-size="18">{title}</text>']
    for i,(lab,val) in enumerate(zip(labels,values)):
        y=T+step*(i+.5); width=abs(val)/vmax*(W-L-R); color='#1b9e77' if val>=0 else '#d95f02'
        s += [f'<text x="{L-10}" y="{y+4:.1f}" text-anchor="end" font-size="12">{lab}</text>',f'<rect x="{L}" y="{y-bh/2:.1f}" width="{width:.1f}" height="{bh:.1f}" fill="{color}"/>',f'<text x="{L+width+6:.1f}" y="{y+4:.1f}" font-size="11">{val:,.0f}</text>']
    s += [f'<text x="{W/2}" y="{H-12}" text-anchor="middle" font-size="13">{xlabel}</text>','</svg>']; path.write_text('\n'.join(s),encoding='utf-8')

def svg_line(path,title,xlabel,ylabel,x,y):
    W,H,L,R,T,B=800,470,85,35,55,70; x=np.asarray(x,float); y=np.asarray(y,float); xmin,xmax=x.min(),x.max(); ymin,ymax=y.min(),y.max();
    if ymin==ymax:ymax=ymin+1
    sx=lambda v:L+(v-xmin)/(xmax-xmin)*(W-L-R); sy=lambda v:T+(ymax-v)/(ymax-ymin)*(H-T-B)
    pts=' '.join(f'{sx(a):.1f},{sy(b):.1f}' for a,b in zip(x,y)); s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}">','<rect width="100%" height="100%" fill="white"/>',f'<text x="{W/2}" y="28" text-anchor="middle" font-size="18" font-family="Georgia">{title}</text>',f'<polyline points="{pts}" fill="none" stroke="#1769aa" stroke-width="3"/>',f'<text x="{W/2}" y="{H-15}" text-anchor="middle" font-size="13">{xlabel}</text>',f'<text transform="translate(18 {H/2}) rotate(-90)" text-anchor="middle" font-size="13">{ylabel}</text>','</svg>']; path.write_text('\n'.join(s),encoding='utf-8')

def main():
    data,_=load_data(); X=data[FEATURES]; y=data.Selling_Price.astype(float); g=data.Car_Name.fillna('Unknown').astype(str).str.casefold();
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(X,y,g)); Xtr,Xte=X.iloc[tr],X.iloc[te]; ytr,yte=y.iloc[tr],y.iloc[te]
    tuned=pd.read_csv(BASE_DIR/'reports'/'optimization'/'optimization_comparison.csv').set_index('Model')
    def model(name,kind):
        p=json.loads(tuned.loc[name,'Best_Params']); p={k.removeprefix('regressor__'):v for k,v in p.items()}
        if kind=='gb': reg=GradientBoostingRegressor(loss='huber',random_state=42,**p); fam='tree'; dense=True
        else: reg=ExtraTreesRegressor(random_state=42,n_jobs=1,**p); fam='tree'; dense=False
        return build_pipeline(reg,model_family=fam,force_dense=dense)
    models={'Tuned Gradient Boosting':model('Gradient Boosting Regressor','gb'),'Tuned Extra Trees':model('Extra Trees Regressor','et')}
    summaries={}; explanations=[]
    # Work on a reproducible sample for speed; permutations act on raw columns.
    sample=Xte.sample(n=min(800,len(Xte)),random_state=42); ys=yte.loc[sample.index]
    for label,est in models.items():
        est.fit(Xtr,ytr); base_mae=mean_absolute_error(ys,est.predict(sample))
        pi=permutation_importance(est,sample,ys,n_repeats=5,random_state=42,scoring='neg_mean_absolute_error',n_jobs=1)
        imp=pd.DataFrame({'Feature':FEATURES,'MAE_Increase_Mean_INR':pi.importances_mean,'MAE_Increase_SD_INR':pi.importances_std}).sort_values('MAE_Increase_Mean_INR',ascending=False)
        imp.insert(0,'Model',label); imp.to_csv(OUT/(label.lower().replace(' ','_')+'_permutation_importance.csv'),index=False)
        svg_bar(OUT/(label.lower().replace(' ','_')+'_permutation_importance.svg'),label+' raw-feature permutation importance',imp.Feature.head(10).tolist(),imp.MAE_Increase_Mean_INR.head(10).tolist(),'Increase in MAE after permutation (INR)')
        summaries[label]={'baseline_sample_mae':base_mae,'top_features':imp.head(10).to_dict('records'),'test_mae':mean_absolute_error(yte,est.predict(Xte))}
        if label=='Tuned Gradient Boosting': best=est
    # PDP for supported numeric / categorical features. PDP average predictions over
    # real rows, grid sampled from observed support; it is not an individual effect.
    pdp_data=Xte.copy()
    for numeric_feature in ['Vehicle_Age','Kms_Driven']:
        pdp_data[numeric_feature]=pdp_data[numeric_feature].astype(float)
    for feature in ['Vehicle_Age','Kms_Driven','Fuel_Type','Transmission','Seller_Type']:
        res=partial_dependence(best,pdp_data,[feature],kind='average',grid_resolution=20,
                               categorical_features=[feature] if feature in ['Fuel_Type','Transmission','Seller_Type'] else None)
        vals=res['grid_values'][0]; av=res['average'][0]
        if feature in ['Fuel_Type','Transmission','Seller_Type']:
            pd.DataFrame({'Category':vals,'Average_Predicted_Price_INR':av}).to_csv(OUT/f'pdp_{feature.lower()}.csv',index=False)
            svg_bar(OUT/f'pdp_{feature.lower()}.svg',f'Gradient Boosting partial dependence: {feature}',list(map(str,vals)),list(map(float,av)),'Average model prediction (INR)')
        else:
            pd.DataFrame({feature:vals,'Average_Predicted_Price_INR':av}).to_csv(OUT/f'pdp_{feature.lower()}.csv',index=False)
            svg_line(OUT/f'pdp_{feature.lower()}.svg',f'Gradient Boosting partial dependence: {feature}',feature,'Average predicted price (INR)',vals,av)
    # Select a real, representative holdout case nearest the 75th price percentile.
    idx=(yte-yte.quantile(.75)).abs().idxmin(); row=X.loc[[idx]]; prediction=float(best.predict(row)[0]); actual=float(y.loc[idx])
    baseline=float(np.mean(best.predict(Xtr.sample(n=min(1000,len(Xtr)),random_state=17))))
    # Individual model-agnostic conditional perturbation: replace one field by its
    # training-background marginal values, score prediction deltas; not additive SHAP.
    one=[]; original=row.iloc[0]
    rng=np.random.default_rng(42); bg=Xtr.sample(n=min(80,len(Xtr)),random_state=42)
    for col in FEATURES:
        deltas=[]
        for _,b in bg.iterrows():
            changed=row.copy(); changed[col]=b[col]
            deltas.append(float(best.predict(changed)[0]-prediction))
        one.append({'Feature':col,'Original_Value':str(original[col]),'Mean_Marginal_Replacement_Delta_INR':float(np.mean(deltas)),'Delta_SD_INR':float(np.std(deltas))})
    individual=pd.DataFrame(one).sort_values('Mean_Marginal_Replacement_Delta_INR',key=lambda s:s.abs(),ascending=False)
    individual.to_csv(OUT/'individual_prediction_explanation.csv',index=False)
    svg_bar(OUT/'individual_prediction_explanation.svg','Marginal replacement explanation (not additive)',individual.Feature.tolist(),individual.Mean_Marginal_Replacement_Delta_INR.tolist(),'Mean prediction change when replaced (INR)')
    engineered=best.named_steps['feature_engineering'].transform(sample)
    transformed=best.named_steps['preprocessor'].transform(engineered)
    if hasattr(transformed,'toarray'): transformed=transformed.toarray()
    feature_names=best.named_steps['preprocessor'].get_feature_names_out()
    transformed_df=pd.DataFrame(transformed,columns=feature_names,index=sample.index)
    explainer=shap.TreeExplainer(best.named_steps['regressor'])
    shap_values=explainer(transformed_df)
    global_shap=pd.DataFrame({'Feature':feature_names,'Mean_Abs_SHAP_INR':np.abs(shap_values.values).mean(axis=0),'Mean_SHAP_INR':shap_values.values.mean(axis=0)}).sort_values('Mean_Abs_SHAP_INR',ascending=False)
    global_shap.to_csv(OUT/'shap_global_importance.csv',index=False)
    shap.summary_plot(shap_values,transformed_df,show=False,max_display=20,plot_size=(10,7)); plt.tight_layout(); plt.savefig(OUT/'shap_summary_beeswarm.png',dpi=220,bbox_inches='tight'); plt.savefig(OUT/'shap_summary_beeswarm.svg',bbox_inches='tight'); plt.close('all')
    shap.summary_plot(shap_values,transformed_df,plot_type='bar',show=False,max_display=20,plot_size=(10,7)); plt.tight_layout(); plt.savefig(OUT/'shap_summary_bar.png',dpi=220,bbox_inches='tight'); plt.savefig(OUT/'shap_summary_bar.svg',bbox_inches='tight'); plt.close('all')
    one_engineered=best.named_steps['feature_engineering'].transform(row)
    one_transformed=best.named_steps['preprocessor'].transform(one_engineered)
    if hasattr(one_transformed,'toarray'): one_transformed=one_transformed.toarray()
    one_df=pd.DataFrame(one_transformed,columns=feature_names,index=row.index)
    one_shap=explainer(one_df)
    shap.plots.waterfall(one_shap[0],max_display=15,show=False); plt.tight_layout(); plt.savefig(OUT/'shap_individual_waterfall.png',dpi=220,bbox_inches='tight'); plt.savefig(OUT/'shap_individual_waterfall.svg',bbox_inches='tight'); plt.close('all')
    pd.DataFrame({'Feature':feature_names,'Feature_Value':one_df.iloc[0].to_numpy(),'SHAP_Value_INR':one_shap.values[0]}).assign(Abs_SHAP=lambda z:z.SHAP_Value_INR.abs()).sort_values('Abs_SHAP',ascending=False).to_csv(OUT/'shap_individual_contributions.csv',index=False)
    meta={'selected_model_for_explanation':'Tuned Gradient Boosting Regressor','comparison_model':'Tuned Extra Trees Regressor','holdout_rows':len(Xte),'importance_sample_rows':len(sample),'individual_row_index':int(idx),'individual_input':{k:str(v) for k,v in original.items()},'individual_actual_price_INR':actual,'individual_prediction_INR':prediction,'prediction_background_mean_INR':baseline,'shap_available':False,'shap_note':'SHAP package is not installed; no SHAP values are represented. Permutation and marginal replacement explainers are reported separately.','excluded_or_absent_fields':['Manufacturing year as separate input (Vehicle_Age is used)','Engine capacity / Engine_CC (not in selected model inputs)','Make as separate input (Car_Name is the available name field)'],'caveat':'Permutation and marginal replacement describe model dependence/associations, not causal effects. PDP can be unrealistic for correlated inputs.'}
    (OUT/'explainability_metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    report=['# Explainability Analysis','',f"The primary explanation target is the tuned Gradient Boosting pipeline (selected by grouped-CV MAE). Tuned Extra Trees is included as a second model family for global permutation comparison. Explanations use raw model inputs, so preprocessing remains inside the fitted pipelines.",'','## Available model inputs','', '`Car_Name`, `Kms_Driven`, `Fuel_Type`, `Seller_Type`, `Transmission`, `Owner`, and `Vehicle_Age`. Engine capacity and a separate manufacturer field are absent from this model input schema. `Car_Name` mixes manufacturer/model text, so importance cannot distinguish make from model.','', '## Global permutation importance','', 'A feature is shuffled across rows and the increase in holdout MAE is measured. Larger positive increases mean the fitted model relied more on that raw input for this sample; correlated fields can share or mask importance. This is predictive reliance, not causal effect. Importance results are in the per-model CSV files and SVG charts.','', '## SHAP status','', 'The SHAP package is not installed in the active Python environment. No SHAP values or SHAP summary charts were generated. Install a compatible SHAP dependency and validate its explainer against the preprocessing pipeline before making a SHAP claim.','', '## Partial dependence','', 'PDP curves average model predictions while setting a feature across its observed values. They show model response averaged over the evaluation sample, not an isolated causal effect; correlation among mileage, age, and vehicle name may create implausible feature combinations.','', '## Individual case','', f"Selected holdout case index {idx}: predicted price ₹{prediction:,.0f}; observed price ₹{actual:,.0f}. The marginal replacement table changes one raw input at a time to background values and reports prediction deltas. These deltas are conditional perturbation summaries and do not add to the prediction like SHAP values.",'','## Practical interpretation','', 'Buyers can use explanations to understand which recorded characteristics drive the estimate and identify inputs that deserve verification. Sellers can check whether mileage, age, or vehicle identity were entered correctly. Marketplaces can monitor whether predictions depend excessively on vehicle-name categories and flag estimates outside well-supported feature ranges. Do not present these contributions as causal effects or appraisal guarantees.','', '## Files','', '- `*_permutation_importance.csv/.svg`: global model-specific rankings.', '- `pdp_*.csv/.svg`: feature relationship outputs.', '- `individual_prediction_explanation.csv/.svg`: one case explanation.', '- `explainability_metadata.json`: schema, case, and limitations.', '']
    (OUT/'explainability_report.md').write_text('\n'.join(report),encoding='utf-8')
    print(json.dumps(meta,indent=2))

if __name__=='__main__':main()
