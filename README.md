# Workforce Attrition Intelligence

**An end-to-end, explainable people-analytics pipeline: predictive modelling, model interpretability, and survival analysis on employee attrition — with an interactive decision dashboard.**

🔗 **[Live dashboard →](https://Prathikkshaa.github.io/workforce-attrition-intelligence/)**  ·  📄 **[Insights report (PDF)](reports/Workforce_Attrition_Intelligence.pdf)**  ·  📓 **[Open notebook in Colab](https://colab.research.google.com/github/Prathikkshaa/workforce-attrition-intelligence/blob/main/notebook/Workforce_Attrition_Intelligence.ipynb)**

---

## What this is

A workforce-intelligence project that takes raw HR data and produces a decision tool, not just a model. It answers three questions with three independent statistical methods:

- **Who** is likely to leave? → logistic regression + gradient boosting
- **Why** is a specific person at risk? → SHAP per-employee explanations
- **When** do people tend to leave, and what accelerates it? → Kaplan-Meier + Cox proportional hazards

Built on the [IBM HR Analytics Employee Attrition dataset](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) (1,470 employees, 30 features, 16.1% attrition).

## Headline results

| Method | Metric | Result |
|---|---|---|
| Logistic regression (balanced) | ROC-AUC | **0.808** |
| XGBoost (imbalance-handled, threshold-tuned) | Leaver recall | **0.64** |
| Cox proportional hazards | Concordance index | **0.887** |

**Top attrition drivers — consistent across all three models:**

- **Overtime** — odds ratio **5.4**, hazard ratio **2.1**; overtime employees leave at 30.5% vs 10.4%
- **Single marital status** — OR 2.8 · **Frequent travel** — OR 2.4
- **Protective factors:** job involvement (OR 0.58), job satisfaction (0.68), environment satisfaction (0.69), work-life balance (0.74)

## An honest modelling note

Logistic regression **outperforms** XGBoost on ranking here (AUC 0.808 vs 0.754) — expected on a small, largely linear dataset. XGBoost is kept not for raw accuracy but because **SHAP** decomposes each individual prediction into the exact factors driving it, which is what turns a score into a manager-actionable decision. Picking the interpretable winner where it wins, and the complex model only where it adds something, is the point.

## The dashboard

A single self-contained HTML file (`dashboard/`, also served as `index.html`) — no server, no dependencies, fully offline. Features:

- 6 live KPI cards, 6 cross-filtering charts (click any bar/segment to filter everything)
- Risk-tier composition, attrition by department & role, risk-score distribution, top SHAP drivers
- Searchable, sortable, paginated employee drill-through with per-person risk scores and drivers

The model scores every employee into a risk tier and attaches their top-2 personal drivers (`data/employee_attrition_scored.csv`) — the same file feeds an equivalent Power BI build.

## Repository structure

```
├── index.html                    # live dashboard (GitHub Pages entry point)
├── dashboard/                    # same dashboard, named copy
├── notebook/
│   ├── Workforce_Attrition_Intelligence.ipynb   # runnable Colab pipeline
│   └── pipeline.py               # script version
├── data/employee_attrition_scored.csv           # model output (Power BI input)
├── reports/Workforce_Attrition_Intelligence.pdf # 7-page insights report
└── figures/                      # all generated visuals
```

## Run it yourself

**Colab:** click the badge above — runs top to bottom in ~2 minutes, installs its own dependencies.

**Locally:**
```bash
pip install -r requirements.txt
jupyter notebook notebook/Workforce_Attrition_Intelligence.ipynb
# or, headless:
python notebook/pipeline.py
```

## Stack

Python · pandas · scikit-learn · XGBoost · SHAP · lifelines · statsmodels · matplotlib/seaborn · Chart.js (dashboard)

## Limitations

The IBM dataset is **synthetic**. Results demonstrate methodology, not real business outcomes — there are no causal claims here, only associations. Findings should guide retention hypotheses, never automated personnel decisions.

---

*Built by Prathikkshaa R — people analytics, workforce intelligence, AI-native tooling.*
