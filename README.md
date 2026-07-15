# Part 2 — Supervised Machine Learning Model: Build, Train, and Evaluate

Builds on `cleaned_data.csv` from Part 1 (IT Helpdesk Ticket Analytics, 97,498 rows).

---

## Task 1 — Targets and feature matrix 

**Regression label (y_reg):** `Resolution Time (Days)`, the continuous target.

**Classification label (y_clf):** I defined SLA breach as 1 if `Resolution Time (Days) > 6`, and 0 otherwise. Six days felt like a reasonable stand-in for a "resolve within a business week" SLA that a real support team might actually use. At this cutoff, 29.7% of tickets end up breaching — which is a real imbalance, and it's below the 35% threshold the assignment flags as needing attention. I actually tried a few different cutoffs before landing on 6 days. A median split would have given a clean 50/50 and made the whole class-imbalance section pointless, so I picked a threshold that reflects an actual business rule instead of one that's just mathematically convenient.

**Building X:** I dropped anything from the cleaned dataset that was either an identifier, PII, or would leak information about the target.

| Dropped column | Why |
|---|---|
| `ID Ticket` | Just an identifier, carries no signal |
| `Ticket Date` | Not usable in raw form — I pulled `ticket_month` and `ticket_dayofweek` out of it instead |
| `Employee ID`, `Agent ID` | Identifiers. Whether a ticket even has an agent assigned is captured separately as `agent_assigned` |
| `Full Name`, `Email` | PII |
| `Year/Month/Day of Birth` | Already folded into `Agent_age` back in Part 1 |
| `Severity`, `Priority` (text versions) | Superseded by `Severity_level` / `Priority_level`, which were already ordinally encoded in Part 1 |
| `Resolution Time (Days)` | This is literally y_reg. Leaving it in X would mean the regression model gets to see its own answer, and since y_clf is derived from it too, it's just as much of a problem for the classifier |
| `Satisfaction Rate` | This one's a bit more subtle — a customer can't rate their satisfaction until *after* the ticket closes. If I let the model use it to predict resolution time or SLA breach, I'd be handing it information from the future relative to what it's supposed to predict. So it's out entirely, not just handled carefully. |

What's left: `Priority_level`, `Severity_level`, `Agent_age`, `ticket_month`, `ticket_dayofweek`, `agent_assigned`, plus one-hot columns for `Request Category` and `Issue Type`. That's 10 features across all 97,498 rows.

---

## Task 2 — Categorical encoding

**Columns with a real order, already label-encoded back in Part 1:** `Priority_level` (0 = Unassigned up to 3 = High) and `Severity_level` (0 = Unclassified up to 4 = Urgent) came straight out of the text versions of `Priority`/`Severity` during the dtype-correction step in Part 1. Since that integer coding already respects the actual order (Low is less than Normal is less than High, etc.), there was nothing left to do here except reuse them. I did fill the leftover nulls though — 6,824 of them in `Priority_level`, from tickets that hadn't been triaged yet — with the median value of 2.0.

**Columns with no natural order — one-hot encoded instead:** `Request Category` (Hardware, Login Access, Software, System) and `Issue Type` (IT Request vs IT Error) don't have any inherent ranking. Software isn't "more" than Hardware in any meaningful sense. So these got one-hot encoded with `pd.get_dummies(drop_first=True)`.

Why not just label-encode these too? If I mapped Hardware→0, Login Access→1, Software→2, System→3, a linear model would treat that as an actual numeric scale. It would start assuming things like "System is 3 units more than Hardware" or that the gap between Hardware and Login Access equals the gap between Software and System — none of which means anything for category labels that are really just names. One-hot encoding sidesteps this by giving each category its own independent flag, so the model can learn a separate effect for each one without any assumption of ordering baked in. While I was at it, I also filled the remaining nulls in `Agent_age` (unassigned tickets) with the median, 35.0.

---

## Task 3 — Leak-free split and scaling

```python
X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = train_test_split(
    X, y_reg, y_clf, test_size=0.2, random_state=42
)
scaler = StandardScaler()
scaler.fit(X_train)                      # fit only on training data
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

The reason fitting the scaler on the whole dataset (train + test combined) counts as leakage: `StandardScaler` needs a mean and standard deviation to do its job, and if it computes those from both sets together, the training process ends up "knowing" something about the test set's distribution before it should. In a real deployment, you obviously don't have access to future data's statistics ahead of time — that's the whole point of a held-out test set, to simulate genuinely unseen data. So the scaler only ever sees `X_train` during `fit()`, and the same fitted transform gets applied to both sets afterward.

Split sizes: 77,998 rows in training, 19,500 in test.

---

## Task 4 — Regression: Linear Regression vs Ridge

| Model | MSE | R² |
|---|---|---|
| Linear Regression | 9.5538 | 0.5058 |
| Ridge (alpha=1.0) | 9.5538 | 0.5058 |

Top 3 features by absolute coefficient size (features are standardized, so these are directly comparable):

| Feature | Coefficient |
|---|---|
| `Request Category_Login Access` | -3.342 |
| `Request Category_Software` | -0.954 |
| `Priority_level` | -0.835 |

Since I scaled the features first, each coefficient tells you how many days the predicted resolution time shifts for a one-standard-deviation change in that feature, everything else held constant. The biggest one by far is `Request Category_Login Access` at -3.34 — meaning, relative to Hardware (the category absorbed into the intercept, since it got dropped by `drop_first`), a Login Access ticket is predicted to resolve about 3.34 days faster. That tracks with everything from Part 1 about how quickly login/access issues get closed out. Negative coefficients push the prediction down (faster), positive ones push it up — `Issue Type_IT Request` came in at +0.83, suggesting IT Requests generally take a bit longer than IT Errors once you control for category and priority.

As for why Ridge and plain OLS landed on basically the same answer: Ridge's L2 penalty shrinks coefficients toward zero, and that matters most when your features are highly correlated or your coefficients are large and unstable. Here, none of that's really true — the biggest coefficient is only around 3.3, and the one-hot/ordinal features aren't tangled up with each other much. So alpha=1.0 just doesn't have much to shrink. If I cranked alpha up to 50 or 100, or ran this on a dataset with more collinearity, I'd expect to actually see Ridge pull away from OLS.

---

## Task 5a — Classification: Logistic Regression

Checked the class split first: `y_clf_train.value_counts(normalize=True)` came back 70.32% No-Breach and 29.68% SLA Breach. Since the minority class sits under 35%, this needed some kind of imbalance handling.

I went with `class_weight='balanced'` rather than SMOTE. It reweights the loss function based on how frequent each class is, so the model can't just get away with ignoring the minority class — and it does this without generating any synthetic rows, so the training data stays exactly what it is, which makes the whole thing easier to audit later. SMOTE tends to be more worth it when the imbalance is severe (something like 95/5), where synthesizing new minority examples actually adds information rather than just interpolating between points you already had plenty of.

**Confusion matrix** (rows are actual, columns are predicted):
```
                Predicted No Breach   Predicted Breach
Actual No Breach        8,778               4,895
Actual Breach              669               5,158
```

**Classification report:**
| Class | Precision | Recall | F1 |
|---|---|---|---|
| No Breach | 0.93 | 0.64 | 0.76 |
| SLA Breach | 0.51 | 0.89 | 0.65 |
| Accuracy | | | 0.71 |

AUC came out to 0.834.

**Precision and Recall, written out:**
- Precision = TP / (TP + FP)
- Recall = TP / (TP + FN)

**Which one matters more here?** I'd say recall, and it's not a close call. Think about what a false negative actually costs versus a false positive. If the model says "no breach" and it's wrong, the ticket just sails past its deadline with nobody watching it — that's the bad outcome. A false positive just means an agent glances at a ticket that turns out to be fine, which is a minor waste of attention at worst. Given that asymmetry, it makes sense that I picked `class_weight='balanced'` earlier — it's already nudging the model toward catching more real breaches (recall of 0.89 for that class) even though it costs some precision (0.51).

**What does AUC = 0.834 actually mean?** Picture grabbing one ticket that really did breach SLA and one that didn't, at random. AUC is the probability the model ranks the breach ticket as riskier than the non-breach one. At 0.834, that's solidly better than a coin flip (0.5) and gets into the range most people would call "good" separation — not bad at all for a linear model running on a fairly small feature set.

---

## Task 5b — Decision-threshold sensitivity

| Threshold | Precision | Recall | F1 |
|---|---|---|---|
| 0.30 | 0.458 | 0.974 | 0.623 |
| 0.40 | 0.474 | 0.946 | 0.632 |
| 0.50 | 0.513 | 0.885 | 0.650 |
| 0.60 | 0.565 | 0.738 | 0.640 |
| 0.70 | 0.615 | 0.514 | 0.560 |

Same formulas as above apply here too.

**Threshold that maximizes F1:** 0.50, landing at an F1 of 0.650. That happens to be the model's default cutoff already, so there was nothing to actually change to hit this point.

**Which metric matters more?** Same answer as Task 5a — recall. Missing a genuine SLA breach costs more than a false alarm does.

**Would I move the threshold, and what would it cost?** Given recall is the priority, I'd lower it — down to somewhere around 0.30–0.40. Recall jumps to 0.946 at 0.40 and 0.974 at 0.30. The catch is precision drops with it, down to 0.474 and 0.458 respectively, so a lot more tickets get flagged that ultimately turn out fine. For a system whose whole job is early warning, I think that trade is worth making — better to over-flag a bit than let something real slip through unnoticed — but it's a genuine cost, and whoever's actually staffing the response to those flags should be in on that decision, not just told about it after the fact.

---

## Task 6 — Regularization experiment

| Model | Precision | Recall | AUC |
|---|---|---|---|
| C=1.0 (baseline) | 0.5131 | 0.8852 | 0.8343 |
| C=0.01 (strong L2) | 0.5130 | 0.8842 | 0.8346 |

In scikit-learn's LogisticRegression, `C` works backwards from what you might expect — it's the inverse of regularization strength, so a smaller C means stronger regularization. Dropping from C=1.0 to C=0.01 applies a lot more shrinkage to the coefficients. And yet basically nothing changed — precision, recall, and AUC are all within a hair of each other. This lines up with what happened in Task 4 with Ridge: this dataset's real signal is concentrated in a handful of strong, cleanly-separated features (mainly `Request Category` and `Priority_level`), not spread thin across a lot of noisy or overlapping ones. There isn't much overfitting going on for stronger regularization to actually fix, so C=1.0 and C=0.01 end up in nearly the same place.

---

## Task 7 — Bootstrap confidence interval for AUC difference

Ran 500 bootstrap resamples of the test set (`np.random.choice` with replacement), computing AUC(C=1.0) minus AUC(C=0.01) each time.

- Mean AUC difference: -0.0003
- 95% CI (2.5th to 97.5th percentile): [-0.0005, -0.0000]
- Does the interval exclude zero? Yes.

Technically, this means the tiny gap between the two models holds up consistently across resamples rather than being random noise — with 19,500 test rows, even a very small but consistent effect can produce an interval that doesn't touch zero. But I want to be honest about what this actually means in practice: the difference is about three-hundredths of a percentage point, and it's actually going the "wrong" direction — the more heavily regularized model (C=0.01) is marginally *better*, not worse. So while it's statistically real, it's not practically meaningful. I wouldn't pick between these two models based on this number alone. If anything, I'd just default to C=1.0 unless there's a specific reason to expect overfitting down the line (like training on a much smaller dataset in the future).

---

## Files in this repository

- `train_model.ipynb` — notebook covering all of Part 2
- `cleaned_data.csv` — input, produced in Part 1
- `README.md` — this file

## How to Reproduce

### 1. Clone the repository

```bash
git clone https://github.com/Jayaprada6/Part2.git
cd Part2
```

### 2. Install the required packages

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn jupyter
```

### 3. Launch Jupyter Notebook

```bash
jupyter notebook
```

or

```bash
jupyter lab
```

### 4. Open the notebook

Open `train_model.ipynb`.

### 5. Run all cells

Run the notebook top to bottom to train the models, evaluate them, and regenerate the output files.
