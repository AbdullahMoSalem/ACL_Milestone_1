# Formula 1 Podium Prediction

**Team 64**

| ID | Name |
|---|---|
| 58-5121 | Mariam Ashraf Ali Elhariry |
| 58-5643 | Nedal Sameh Gabr Attia |
| 58-11820 | Abdullah Mohamed Salem Mohamed Salem |
| 58-6553 | Omar Khaled Ali Maher Ahmed Zaki |

**Kaggle notebook:** https://www.kaggle.com/code/abdullahmohamedsalem/acl-milestone-1-f1-podium-prediction  
**Report:** [`Milestone_1_Report_Team64.pdf`](Milestone_1_Report_Team64.pdf)

An end-to-end data science project on the Formula 1 World Championship dataset: data auditing and cleaning, data engineering questions, leakage-safe feature engineering, predictive modeling, experiments, explainability, and an inference function.

**Task:** predict whether a driver finishes on the **podium (top 3)** in a race, using only information available **after qualifying and before the race starts**.

Everything lives in one notebook: `acl-milestone-1-f1-podium-prediction.ipynb`.

## Dataset

[Formula 1 World Championship (Rohan Rao, Kaggle)](https://www.kaggle.com/datasets/rohanrao/formula-1-world-championship-1950-2020). The notebook loads all 14 CSV tables (`results`, `races`, `drivers`, `constructors`, `qualifying`, `circuits`, `standings`, `lap_times`, `pit_stops`, `sprint_results`, etc.). The notebook reads them from a Kaggle input path:

```python
path = '/kaggle/input/datasets/rohanrao/formula-1-world-championship-1950-2020/'
```

If you run it elsewhere, download the dataset and change `path`.

## Notebook structure

| # | Section | What it covers |
|---|---------|----------------|
| 1 | Data Cleaning and Auditing | EDA before cleaning, `\N` sentinel audit, per-table cleaning, integrity validation (including `sprint_results`), EDA after cleaning, base modeling table |
| 2 | Data Engineering Questions | Q1 front-row conversion, Q2 home advantage, Q3 mechanical retirements |
| 3 | Feature Selection & Engineering | Leakage-safe features, supporting evidence, train/validation/test split, preprocessing |
| 4 | Predictive Modeling | Grid-position baseline, logistic regression, random forest, shallow neural network (MLP) |
| 5 | Experiments | Feature-group ablation, preprocessing-order experiments on the final models |
| 6 | Model Explainability (XAI) | Permutation importance, SHAP, LIME |
| 7 | Inference Function | Score a new pre-race record |
| 8 | Report Summary | Findings and known limitations |

## Design principles

* **Prediction cutoff = after qualifying, before the race.** Columns that describe the current race (`positionOrder`, `points`, `laps`, `statusId`, `positionText_*`) and tables such as `lap_times`, `pit_stops`, standings and `constructor_results` are used only to build the target or to answer Question 3. They are never features for the same race.
* **No statistics are learned from the whole dataset during cleaning.** Anything that needs a fitted value (medians, modes) is deferred to the modeling pipeline and fitted on the training split only.
* **`raw` is never modified**, so before/after cleaning comparisons are always possible.
* **Leakage is tested.** Rolling driver and constructor features use only earlier races (`shift(1)` within driver, in date order) and are verified with a brute-force leakage test. Standings features come from the previous round.
* **Time-based split with forward-chaining CV.** No random shuffling across seasons.

## Findings

### Data engineering questions

* **Q1: Front-row conversion by circuit.** Front-row starters converted to podiums 64.7% of the time before 2014 and 73.7% from 2014. There is no statistically detectable change in the circuit ranking. Qualifying on the front row but starting further back (penalties) drops the podium rate to 28.9%, versus 70.4% for drivers who qualified and started there.
* **Q2: Home advantage.** None after controlling for starting position. The raw home podium rate (11.8%) is lower than away (13.8%), but the adjusted odds ratio is about 0.93 to 0.96 with confidence intervals that contain 1. `home_race` is therefore not used as a model feature.
* **Q3: Mechanical retirements by constructor.** The league-wide rate fell from 9.2% of starts (2014-21) to 5.7% (2022-24). Renamed teams are grouped into lineages (for example Toro Rosso / AlphaTauri / RB) via a reviewable `LINEAGE` mapping, which removes naming artefacts from the per-name view.

### Features

| Group | Features |
|---|---|
| Grid | `grid`, `grid_zero` |
| Qualifying | `quali_position`, `quali_gap_pct` |
| Driver form | `drv_podium_rate_last5`, `drv_finish_pct_last5`, `drv_career_podium_rate`, `drv_career_starts` |
| Constructor form | `con_podiums_last5`, `con_best_finish_pct_last5` |
| Standings | `drv_points_share`, `drv_wins`, `con_points_share`, `con_wins`, `season_opener` |
| Context | `driver_age` |

Rejected with evidence: raw lap times, raw championship points, championship position, `has_quali`, `home_race`, and identifier columns.

### Models (test set: 2022-2024 seasons)

The positive class (podium) is roughly 14-15% of rows, so the primary metric is **PR-AUC**, with ROC-AUC and F1 (threshold chosen on validation) as secondary metrics.

| Model | Test PR-AUC |
|---|---|
| "Top 3 on the grid" rule (baseline) | 0.647 |
| Logistic regression | 0.709 |
| Random forest | 0.693 |
| MLP (main model) | 0.709 |

ROC-AUC is 0.935-0.937 for all models. All models beat the grid rule by more than noise; the models differ from each other by less than noise.

## Known limitations

* **Qualifying coverage:** records are complete only from 2003, so the modeling table starts in 2003 and results do not describe earlier eras.
* **Era sensitivity:** models score lower on test than on validation; the each model's weakest test season is 2022 (new regulations) or 2024.
* **Small evaluation sets:** validation has 39 races and test has 68, so differences of about 0.01-0.02 PR-AUC are within noise.
* **Missing information:** weather, tyre strategy, car upgrades, in-race incidents and on-the-day reliability are not in the data.
* **Data quirks:** renamed teams are separate constructors, standings contain retroactive edits, and rookies and new teams have no form history (imputed).
* **Explanations are not causal.**

## Requirements

* Python 3 (the notebook ran on Python 3.13)
* `pandas`, `numpy`, `matplotlib`, `seaborn`
* `missingno`, `statsmodels`, `shap`, `lime` (installed in the first cell via `%pip install`)
* The modeling sections use scikit-learn for logistic regression, random forest and the MLP

Internet access is needed on Kaggle to install `lime`.

## How to run

1. Open the notebook on Kaggle (link above, recommended) with the F1 dataset attached, or locally after downloading the dataset and updating `path`.
2. Use **Run All**. Expect roughly 15 minutes on a standard CPU; model tuning, ablation and SHAP are the slowest parts.
3. Section 7 provides the inference function for scoring new pre-race records. It reports any fields that had to be imputed.

## Repository contents

```
acl-milestone-1-f1-podium-prediction.ipynb   # full analysis: cleaning, EDA, features, models, XAI, inference (run, with outputs)
Milestone_1_Report_Team64.pdf               # analytical report (PDF)
README.md                                   # this file
```
