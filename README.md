# Olympic Athletes: Medal Prediction

**Machine Learning – Project 3**

| | |
|---|---|
| **Student** | Danush Kumar Sekar |
| **Programme** | MSc Big Data and AI |
| **Student ID** | 100008245 |
| **Lecturer** | Anahy Santiago Arguello |

---

## 1. Problem

The dataset contains every athlete in every Olympic event from **Athens 1896 to Rio 2016**: 271,116 rows and 15 columns
(athlete, sex, age, height, weight, country, Games, sport, event, medal).

**Question: can we predict who will win a medal?**

I treat this as a **binary classification** problem:
`Medal_Won = 1` if the athlete won Gold, Silver or Bronze in that event, and `0` otherwise.

To make it a realistic forecast, all models are **trained on the Games up to 2008** and **tested on 2010–2016**
(Vancouver, London, Sochi, Rio). The models never see those Games during training.

## 2. Repository structure

```
olympic-medal-prediction/
├── data/
│   └── athlete_events.csv            # original dataset (unchanged)
├── notebooks/
│   └── Olympic_Medal_Prediction.ipynb  # full workflow, executed, with all outputs
├── src/
│   └── features.py                   # cleaning + feature engineering functions
├── figures/                          # all plots saved by the notebook
├── requirements.txt
└── README.md                         # this report
```

## 3. How to run

```bash
git clone <this-repo-url>
cd olympic-medal-prediction
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd notebooks
jupyter notebook Olympic_Medal_Prediction.ipynb
```

Run all cells from top to bottom. The full run takes about 5 minutes on a normal laptop.
All random seeds are fixed (`random_state=42`), so the results are reproducible.

## 4. Key EDA insights

![Target balance](figures/01_target_balance.png)

- **Imbalanced target:** only **14.7%** of rows are medals. A model that always says "no medal" is 85% accurate but useless,
  so I use **ROC-AUC, PR-AUC, precision, recall and F1** instead of accuracy.
- **The Games changed a lot:** from 380 entries in 1896 to ~13,700 in 2016. Early Games had medal rates above 30%; since 1960 it is about 11–15%.
  The data is not stable over time, which supports a **time-based split**.
- **Country matters:** the USA has the most medals, but the Soviet Union (44%) and East Germany (38%) had the highest medal rate per athlete.
- **Sport matters:** team sports have the highest medal rate per row (the whole team gets medals), while big individual fields
  such as alpine skiing and triathlon are below 6%.
- **Body measurements matter only a little:** medal winners are slightly older, taller and heavier (median 25 y, 178 cm, 73 kg vs 24 y, 175 cm, 69 kg).
- **Sex:** almost the same medal rate for women (15.1%) and men (14.6%).

## 5. Data cleaning

| Step | Reason |
|---|---|
| Removed 1,385 exact duplicate rows | the same result should not count twice |
| Removed *Art Competitions* (1912–1948) | not sport, almost no body data, no longer exists |
| Created `Medal_Won` (0/1) | NaN in `Medal` means "no medal", not missing data |
| Filled missing Age/Height/Weight with the **median of the same sex + sport**, learned **only from the training years** | a gymnast and a basketball player should not get the same height. Using only training data avoids leakage |
| Added `Age_missing`, `Height_missing`, `Weight_missing` flags | missing body data is itself informative (mostly old Games) |

Final dataset: **267,468 rows**.

## 6. Feature engineering

The raw columns don't describe how **strong** an athlete or country is, so I created new features (code in [`src/features.py`](src/features.py)).
**Rule against data leakage:** a feature may only use information that was available **before** the Games started.

| Feature | Meaning |
|---|---|
| `prev_games`, `prev_entries` | the athlete's earlier Olympics / earlier events |
| `prev_medals`, `prev_sport_medals`, `has_prev_medal` | medals the athlete won in **earlier** Games (overall / same sport) |
| `noc_prev_medal_rate` | the country's medal rate in all earlier Games of the same season |
| `noc_sport_prev_medal_rate`, `noc_sport_prev_medals` | the country's earlier success **in this sport** |
| `event_size`, `n_countries_in_event` | how many athletes / countries compete in the event |
| `base_medal_chance` | 3 / number of countries in the event (a simple "fair chance") |
| `team_size` | number of athletes from the same country in the event |
| `is_team_event` | team sport / relay / crew boat / doubles (from the sport and event name only) |
| `delegation_size` | the country's total number of entries at those Games |
| `is_host` | the athlete's country is hosting the Games |
| `BMI` | weight / height² |

Leakage check in the notebook: for **Michael Phelps in 2008**, `prev_medals = 8`. These are his 8 medals from 2004.
His 2008 medals are not included.

![Engineered features](figures/07_engineered_features.png)

- Athletes with **no earlier medal** win in ~13% of entries, but with **one earlier medal** it's ~35%.
- **Host countries** win in 24% of entries vs 14% for others (home advantage).
- Countries in the top fifth of past success in a sport win ~36% of the time vs 6–7% for the bottom fifth.

## 7. Methodology

**Split (by time):**

| Set | Years | Rows | Use |
|---|---|---|---|
| Sub-train | 1896–2000 | 196,031 | fit models while tuning |
| Validation | 2002–2008 | 35,536 | choose hyperparameters and decision threshold |
| Train (= sub-train + validation) | 1896–2008 | 231,567 | final training |
| **Test** | **2010–2016** | **35,901** | final evaluation, used only once |

**Preprocessing:**
- Logistic Regression: StandardScaler for numbers + One-Hot encoding for `Sex, Season, NOC, Sport, Event`
- Tree models: numbers as they are + Ordinal encoding for categories (no scaling needed, and much faster than 1,000+ one-hot columns)

**Models:**
1. Baseline: always predict "no medal"
2. Logistic Regression with **raw columns only** (to measure the effect of feature engineering)
3. Logistic Regression (all features)
4. Decision Tree
5. Random Forest
6. Gradient Boosting (`HistGradientBoostingClassifier`)

**Class imbalance:** `class_weight='balanced'` for LR / DT / RF, and a **tuned decision threshold** for every model
(the threshold with the best F1 on the validation years, then applied unchanged to the test set).

**Tuning:** a small grid per model (e.g. `C` for LR; `max_depth`, `min_samples_leaf` for DT; `min_samples_leaf`, `max_features` for RF;
`learning_rate`, `max_leaf_nodes` for Gradient Boosting), chosen by **PR-AUC on the validation years**.

## 8. Results (test set: 2010–2016)

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| Baseline (always no medal) | 0.500 | 0.858 | 0.000 | 0.000 | 0.000 | 0.500 | 0.142 |
| Logistic Regression (RAW features) | 0.508 | 0.746 | 0.301 | 0.604 | 0.402 | 0.754 | 0.323 |
| Logistic Regression | 0.608 | 0.827 | 0.415 | 0.534 | 0.467 | 0.811 | 0.452 |
| Decision Tree | 0.651 | 0.817 | 0.393 | 0.533 | 0.452 | 0.787 | 0.411 |
| **Random Forest** | 0.413 | 0.818 | 0.403 | **0.600** | **0.482** | 0.818 | **0.476** |
| Gradient Boosting | 0.233 | **0.830** | **0.424** | 0.557 | 0.481 | **0.827** | 0.471 |

![ROC and PR curves](figures/09_roc_pr_curves.png)

**Main findings**
- **Feature engineering made the biggest difference:** the same Logistic Regression goes from PR-AUC 0.323 → 0.452 and ROC-AUC 0.754 → 0.811.
  Switching to Random Forest / Gradient Boosting adds only about 0.02 more.
- **Random Forest and Gradient Boosting are the best and almost tied.** Random Forest has the best PR-AUC and F1, and Gradient Boosting the best ROC-AUC.
  I chose **Random Forest** as the final model because PR-AUC focuses on the medal class.
- **Threshold tuning matters:** at 0.5, Random Forest finds only 47% of medal winners. At the validation-chosen threshold of 0.413 it finds 60%.
- The model is **stable over time**: ROC-AUC 0.81–0.83 in each of the four test Games.

![Confusion matrix](figures/10_confusion_matrix.png)

## 9. Important predictors

Permutation importance (drop in PR-AUC when a column is shuffled) for the final model:

![Permutation importance](figures/11_permutation_importance.png)

1. **Country's past medal rate in this sport** (by far the strongest)
2. **Team event or not**
3. Country's overall past medal rate
4. Country's earlier medals in the sport, delegation size, team size

Personal body data (Age, Height, Weight) are much less important. **Who you represent and which event you enter
predict medals better than your body measurements.**

## 10. Error analysis

| Group (test) | Share of rows | Recall | Precision |
|---|---|---|---|
| Athletes **with** an earlier medal | 11% | 0.92 | 0.43 |
| Athletes **without** an earlier medal | 89% | 0.47 | 0.38 |
| Team events | 37% | 0.71 | 0.45 |
| Individual events | 63% | 0.41 | 0.31 |

The model is good at spotting proven winners and strong teams, and much weaker for first-time Olympians in individual events.

## 11. Limitations

- **Team events inflate medal counts:** one football gold becomes 18+ medal rows. `is_team_event` comes from a name-based rule and can miss unusual old events.
- **No performance data:** no times, scores, rankings or world championship results, which would be the strongest real predictors.
- **Cold start:** 89% of test rows are athletes without an earlier Olympic medal, and for them the model relies only on country and event.
- **Changing countries:** URS, GDR, FRG, EUN, YUG… their history does not carry over to successor codes (e.g. RUS).
- **Imputed body data:** ~22% of height/weight values are filled-in medians.
- **Rows are not independent:** the same athlete appears in several events, and team members share one result.
- **Limited tuning:** small grids and one validation period, to keep the runtime short.

## 12. Conclusions

- Medals **can be predicted to a useful degree**: ROC-AUC ≈ 0.82 and PR-AUC ≈ 0.47 on unseen Games, vs 0.50 / 0.14 for random guessing.
- **Good features matter more than the model.** History and context features improved results far more than switching algorithms.
- The strongest signals are **country strength in the sport, team vs individual event, and the competition size**.
- **Accuracy is misleading** for imbalanced data. Use PR-AUC / recall / F1 and tune the threshold on validation data.
- **Next steps:** add real performance data, model team and individual events separately, and use several time-based validation folds.

## 13. Data source

*120 years of Olympic history: athletes and results* (Kaggle, R. Griffin), based on data from sports-reference.com, provided via the course Teams folder.
