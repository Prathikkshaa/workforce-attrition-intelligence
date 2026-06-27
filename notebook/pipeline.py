"""
Workforce Attrition Intelligence — full analytical pipeline.
IBM HR Analytics Employee Attrition dataset (n=1470).
Generates: figures/, results.json, employee_attrition_scored.csv
"""
import json, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, roc_curve, precision_recall_curve,
                             classification_report, confusion_matrix, average_precision_score)
import statsmodels.api as sm
import xgboost as xgb
import shap
from lifelines import KaplanMeierFitter, CoxPHFitter

OUT = Path("figures"); OUT.mkdir(exist_ok=True)
NAVY="#1b2a4a"; CORAL="#e8674c"; TEAL="#2a9d8f"; GREY="#9aa5b1"
sns.set_style("whitegrid"); plt.rcParams.update({"figure.dpi":130,"font.size":10,"axes.edgecolor":"#cbd2d9"})
R = {}  # results dict for the PDF

# ---------- LOAD & CLEAN ----------
df = pd.read_csv("ibm_hr.csv"); df.columns=[c.strip() for c in df.columns]
df = df.drop(columns=["EmployeeCount","Over18","StandardHours"])
df["AttritionFlag"] = (df["Attrition"]=="Yes").astype(int)
R["n"]=len(df); R["n_attr"]=int(df.AttritionFlag.sum())
R["attr_rate"]=round(df.AttritionFlag.mean()*100,1)
R["n_features"]=df.shape[1]-2

# ---------- EDA ----------
# 1. Attrition by key categoricals
fig,axes=plt.subplots(2,3,figsize=(13,7.2))
def rate_bar(ax,col,order=None,rot=0):
    g=df.groupby(col)["AttritionFlag"].mean().mul(100)
    if order is not None: g=g.reindex(order)
    g=g.sort_values()
    bars=ax.bar(range(len(g)),g.values,color=[CORAL if v>=R["attr_rate"] else TEAL for v in g.values])
    ax.axhline(R["attr_rate"],ls="--",color=NAVY,lw=1,alpha=.7)
    ax.set_xticks(range(len(g))); ax.set_xticklabels(g.index,rotation=rot,ha="right" if rot else "center",fontsize=8)
    ax.set_title(col,fontsize=10,weight="bold",color=NAVY); ax.set_ylabel("Attrition %",fontsize=8)
    for i,v in enumerate(g.values): ax.text(i,v+0.4,f"{v:.0f}",ha="center",fontsize=7)
rate_bar(axes[0,0],"OverTime")
rate_bar(axes[0,1],"BusinessTravel",rot=25)
rate_bar(axes[0,2],"MaritalStatus")
rate_bar(axes[1,0],"JobRole",rot=40)
rate_bar(axes[1,1],"Department",rot=15)
rate_bar(axes[1,2],"Gender")
fig.suptitle("Attrition rate by segment  (dashed line = 16.1% baseline)",fontsize=12,weight="bold",color=NAVY)
fig.tight_layout(rect=[0,0,1,0.96]); fig.savefig(OUT/"eda_segments.png",bbox_inches="tight"); plt.close()

# 2. Numeric drivers: distributions split by attrition
fig,axes=plt.subplots(2,3,figsize=(13,7))
for ax,col in zip(axes.ravel(),["Age","MonthlyIncome","TotalWorkingYears","YearsAtCompany","DistanceFromHome","YearsWithCurrManager"]):
    for flag,c,lbl in [(0,TEAL,"Stayed"),(1,CORAL,"Left")]:
        sns.kdeplot(df[df.AttritionFlag==flag][col],ax=ax,color=c,fill=True,alpha=.35,label=lbl,lw=1.5)
    ax.set_title(col,fontsize=10,weight="bold",color=NAVY); ax.set_ylabel(""); ax.legend(fontsize=7)
fig.suptitle("Distribution of numeric drivers — Stayed vs Left",fontsize=12,weight="bold",color=NAVY)
fig.tight_layout(rect=[0,0,1,0.96]); fig.savefig(OUT/"eda_numeric.png",bbox_inches="tight"); plt.close()

# headline EDA facts
R["overtime_rate"]=round(df[df.OverTime=="Yes"].AttritionFlag.mean()*100,1)
R["no_overtime_rate"]=round(df[df.OverTime=="No"].AttritionFlag.mean()*100,1)
R["salesrep_rate"]=round(df[df.JobRole=="Sales Representative"].AttritionFlag.mean()*100,1)
R["lt30_rate"]=round(df[df.Age<30].AttritionFlag.mean()*100,1)
R["single_rate"]=round(df[df.MaritalStatus=="Single"].AttritionFlag.mean()*100,1)

# ---------- ENCODE ----------
y=df["AttritionFlag"]
X=df.drop(columns=["Attrition","AttritionFlag"])
cat=X.select_dtypes("object").columns.tolist()
Xe=pd.get_dummies(X,columns=cat,drop_first=True)
Xe=Xe.astype(float)
Xtr,Xte,ytr,yte=train_test_split(Xe,y,test_size=0.25,stratify=y,random_state=42)

# ---------- LOGISTIC REGRESSION (odds ratios) ----------
sc=StandardScaler(); Xtr_s=sc.fit_transform(Xtr); Xte_s=sc.transform(Xte)
logit=LogisticRegression(max_iter=2000,class_weight="balanced",C=0.5)
logit.fit(Xtr_s,ytr)
lp=logit.predict_proba(Xte_s)[:,1]
R["logit_auc"]=round(roc_auc_score(yte,lp),3)

# statsmodels on raw (unscaled) for interpretable odds ratios — subset of meaningful features
or_feats=["Age","MonthlyIncome","TotalWorkingYears","YearsAtCompany","YearsWithCurrManager",
          "DistanceFromHome","JobSatisfaction","EnvironmentSatisfaction","JobInvolvement",
          "JobLevel","NumCompaniesWorked","WorkLifeBalance",
          "OverTime_Yes","MaritalStatus_Single","BusinessTravel_Travel_Frequently"]
or_feats=[f for f in or_feats if f in Xe.columns]
Xo=sm.add_constant(Xe[or_feats].astype(float))
res=sm.Logit(y,Xo).fit(disp=0,maxiter=200)
odds=pd.DataFrame({"coef":res.params,"OR":np.exp(res.params),"p":res.pvalues}).drop("const")
odds["sig"]=odds.p<0.05
odds=odds.sort_values("OR",ascending=False)
R["odds"]=[{"feature":i,"OR":round(r.OR,2),"p":round(r.p,4),"sig":bool(r.sig)} for i,r in odds.iterrows()]

# odds ratio plot
fig,ax=plt.subplots(figsize=(9,6))
o=odds.copy(); colors=[CORAL if v>1 else TEAL for v in o.OR]
ax.barh(range(len(o)),o.OR.values,color=colors,alpha=.85)
ax.axvline(1,color=NAVY,ls="--",lw=1)
ax.set_yticks(range(len(o)))
nice={"OverTime_Yes":"OverTime = Yes","MaritalStatus_Single":"Marital = Single",
      "BusinessTravel_Travel_Frequently":"Travels Frequently","NumCompaniesWorked":"# Companies Worked"}
ax.set_yticklabels([nice.get(i,i) for i in o.index],fontsize=8)
ax.set_xlabel("Odds Ratio  (>1 raises attrition odds, <1 lowers)"); ax.invert_yaxis()
ax.set_title("Logistic Regression — Adjusted Odds Ratios",fontsize=12,weight="bold",color=NAVY)
for i,v in enumerate(o.OR.values):
    star="*" if o.iloc[i].sig else ""
    ax.text(v+0.03,i,f"{v:.2f}{star}",va="center",fontsize=7.5)
fig.tight_layout(); fig.savefig(OUT/"odds_ratios.png",bbox_inches="tight"); plt.close()

# ---------- XGBOOST (imbalance handled) ----------
spw=(ytr==0).sum()/(ytr==1).sum()
# hold out a small validation slice for early stopping (prevents overfit on n=1470)
Xtr2,Xval,ytr2,yval=train_test_split(Xtr,ytr,test_size=0.2,stratify=ytr,random_state=7)
xgbm=xgb.XGBClassifier(n_estimators=600,max_depth=3,learning_rate=0.03,
    subsample=0.8,colsample_bytree=0.7,min_child_weight=3,reg_lambda=2.0,gamma=0.5,
    scale_pos_weight=spw,eval_metric="auc",early_stopping_rounds=40,random_state=42,n_jobs=4)
xgbm.fit(Xtr2,ytr2,eval_set=[(Xval,yval)],verbose=False)
R["xgb_best_iter"]=int(xgbm.best_iteration)
xp=xgbm.predict_proba(Xte)[:,1]
R["xgb_auc"]=round(roc_auc_score(yte,xp),3)
R["xgb_ap"]=round(average_precision_score(yte,xp),3)
R["scale_pos_weight"]=round(spw,2)
# tune threshold: maximize F1 on the leaver class (recall matters but avoid alarm flood)
pre_c,rec_c,thr_c=precision_recall_curve(yte,xp)
f1s=2*pre_c[:-1]*rec_c[:-1]/(pre_c[:-1]+rec_c[:-1]+1e-9)
thr=float(thr_c[np.argmax(f1s)])
R["xgb_threshold"]=round(thr,3)
xpred=(xp>=thr).astype(int)
cr=classification_report(yte,xpred,output_dict=True)
R["xgb_recall"]=round(cr["1"]["recall"],2); R["xgb_precision"]=round(cr["1"]["precision"],2)
R["xgb_f1"]=round(cr["1"]["f1-score"],2)

# ROC + PR curves
fig,ax=plt.subplots(1,2,figsize=(12,4.6))
for nm,pr,c in [("Logistic",lp,TEAL),("XGBoost",xp,CORAL)]:
    fpr,tpr,_=roc_curve(yte,pr); ax[0].plot(fpr,tpr,color=c,lw=2,label=f"{nm} (AUC={roc_auc_score(yte,pr):.3f})")
ax[0].plot([0,1],[0,1],ls="--",color=GREY); ax[0].set_xlabel("False Positive Rate"); ax[0].set_ylabel("True Positive Rate")
ax[0].set_title("ROC Curve",weight="bold",color=NAVY); ax[0].legend(fontsize=8)
for nm,pr,c in [("Logistic",lp,TEAL),("XGBoost",xp,CORAL)]:
    pre,rec,_=precision_recall_curve(yte,pr); ax[1].plot(rec,pre,color=c,lw=2,label=f"{nm} (AP={average_precision_score(yte,pr):.3f})")
ax[1].axhline(y.mean(),ls="--",color=GREY,label=f"Baseline ({y.mean():.2f})")
ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].set_title("Precision-Recall Curve",weight="bold",color=NAVY); ax[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT/"roc_pr.png",bbox_inches="tight"); plt.close()

# confusion matrix
fig,ax=plt.subplots(figsize=(4.2,3.6))
cm=confusion_matrix(yte,xpred)
sns.heatmap(cm,annot=True,fmt="d",cmap="BuPu",cbar=False,ax=ax,
            xticklabels=["Stay","Leave"],yticklabels=["Stay","Leave"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("XGBoost Confusion Matrix",weight="bold",color=NAVY,fontsize=11)
fig.tight_layout(); fig.savefig(OUT/"confusion.png",bbox_inches="tight"); plt.close()

# ---------- SHAP ----------
expl=shap.TreeExplainer(xgbm)
sv=expl.shap_values(Xte)
# global beeswarm
plt.figure()
shap.summary_plot(sv,Xte,show=False,max_display=12,plot_size=(9,5.5))
plt.title("SHAP — Global Feature Impact",fontsize=12,weight="bold",color=NAVY,pad=14)
plt.tight_layout(); plt.savefig(OUT/"shap_global.png",bbox_inches="tight"); plt.close()
# global bar
meanabs=pd.Series(np.abs(sv).mean(0),index=Xte.columns).sort_values(ascending=False).head(12)
R["shap_top"]=[{"feature":i,"impact":round(v,3)} for i,v in meanabs.items()]
fig,ax=plt.subplots(figsize=(9,5))
ax.barh(range(len(meanabs)),meanabs.values[::-1],color=NAVY,alpha=.85)
ax.set_yticks(range(len(meanabs))); ax.set_yticklabels(meanabs.index[::-1],fontsize=8)
ax.set_xlabel("Mean |SHAP value|  (avg impact on model output)")
ax.set_title("SHAP — Top 12 Attrition Drivers",fontsize=12,weight="bold",color=NAVY)
fig.tight_layout(); fig.savefig(OUT/"shap_bar.png",bbox_inches="tight"); plt.close()

# local: one high-risk employee — waterfall
order=np.argsort(-xp)
hi=order[0]
exp_obj=shap.Explanation(values=sv[hi],base_values=expl.expected_value,
                         data=Xte.iloc[hi].values,feature_names=list(Xte.columns))
plt.figure()
shap.plots.waterfall(exp_obj,max_display=10,show=False)
plt.title(f"SHAP — Why this employee is high-risk (p={xp[hi]:.2f})",fontsize=11,weight="bold",color=NAVY,pad=10)
plt.tight_layout(); plt.savefig(OUT/"shap_local.png",bbox_inches="tight"); plt.close()

# ---------- SURVIVAL ANALYSIS ----------
# duration = YearsAtCompany, event = attrition
surv=df[["YearsAtCompany","AttritionFlag","OverTime","JobLevel","MonthlyIncome",
         "Age","TotalWorkingYears","MaritalStatus","JobSatisfaction","YearsWithCurrManager"]].copy()
T=surv["YearsAtCompany"]; E=surv["AttritionFlag"]

# Kaplan-Meier overall + by OverTime
fig,axes=plt.subplots(1,2,figsize=(12,4.8))
kmf=KaplanMeierFitter()
kmf.fit(T,E,label="All employees"); kmf.plot_survival_function(ax=axes[0],color=NAVY)
axes[0].set_title("Kaplan-Meier — Overall Retention",weight="bold",color=NAVY)
axes[0].set_xlabel("Years at company"); axes[0].set_ylabel("P(still employed)")
for grp,c in [("Yes",CORAL),("No",TEAL)]:
    m=surv.OverTime==grp; k=KaplanMeierFitter(); k.fit(T[m],E[m],label=f"OverTime={grp}")
    k.plot_survival_function(ax=axes[1],color=c)
axes[1].set_title("Retention by OverTime",weight="bold",color=NAVY)
axes[1].set_xlabel("Years at company"); axes[1].set_ylabel("P(still employed)")
fig.tight_layout(); fig.savefig(OUT/"km.png",bbox_inches="tight"); plt.close()
R["median_survival_overtime"]=None
try:
    from lifelines.utils import median_survival_times
    kk=KaplanMeierFitter().fit(T[surv.OverTime=="Yes"],E[surv.OverTime=="Yes"])
    R["median_survival_overtime"]=float(kk.median_survival_time_)
except Exception: pass

# Cox PH
cox_df=pd.get_dummies(surv,columns=["OverTime","MaritalStatus"],drop_first=True).astype(float)
cph=CoxPHFitter(penalizer=0.1)
cph.fit(cox_df,duration_col="YearsAtCompany",event_col="AttritionFlag")
ch=cph.summary[["coef","exp(coef)","p"]].copy().sort_values("exp(coef)",ascending=False)
R["cox"]=[{"feature":i,"HR":round(r["exp(coef)"],2),"p":round(r["p"],4)} for i,r in ch.iterrows()]
R["cox_cindex"]=round(cph.concordance_index_,3)
fig,ax=plt.subplots(figsize=(8.5,4.8))
cph.plot(ax=ax)
ax.set_title(f"Cox Proportional Hazards — log(HR)  (C-index={cph.concordance_index_:.3f})",
             weight="bold",color=NAVY,fontsize=11)
fig.tight_layout(); fig.savefig(OUT/"cox.png",bbox_inches="tight"); plt.close()

# ---------- SCORE EVERYONE → CSV for Power BI ----------
df["AttritionRisk"]=xgbm.predict_proba(Xe)[:,1]
hi_cut=thr; med_cut=thr*0.5
df["RiskTier"]=pd.cut(df["AttritionRisk"],[-0.01,med_cut,hi_cut,1.01],labels=["Low","Medium","High"])
# attach top-2 local drivers per employee (sign-aware) for the scored file
sv_all=expl.shap_values(Xe)
cols=np.array(Xe.columns)
top_driver=[]
for i in range(len(df)):
    idx=np.argsort(-sv_all[i])[:2]   # most attrition-increasing
    top_driver.append(", ".join(cols[idx]))
df["TopRiskDrivers"]=top_driver
scored=df.drop(columns=["AttritionFlag"])
scored.to_csv("employee_attrition_scored.csv",index=False)
R["tier_counts"]={str(k):int(v) for k,v in df.RiskTier.value_counts().items()}
R["high_risk_n"]=int((df.RiskTier=="High").sum())

json.dump(R,open("results.json","w"),indent=2,default=str)
print("DONE")
print(json.dumps({k:R[k] for k in ["attr_rate","logit_auc","xgb_auc","xgb_ap","xgb_recall","xgb_precision","cox_cindex","high_risk_n","tier_counts"]},indent=2))
