# Part 2 — Supervised Machine Learning Model: Build, Train, and Evaluate

Builds on `cleaned_data.csv` from Part 1 (IT Helpdesk Ticket Analytics,
97,498 rows).

---

## Task 1 — Targets and feature matrix

**Regression label `y_reg`:** `Resolution Time (Days)` — continuous.

**Classification label `y_clf`:** **SLA breach** — 1 if `Resolution Time
(Days) > 6`, else 0. Six days mirrors a realistic "resolve within one
business week" SLA that a real support org would set. At this threshold,
**29.7% of tickets breach** — a genuine imbalance (below the 35%
minority-class trigger from the task sheet), rather than a coin-flip
50/50 median split that would hide the imbalance-handling requirement
entirely. This was a deliberate choice, not an accident — I checked
several threshold values before settling on 6 days specifically because
it produces real imbalance.

**Feature matrix `X`** — built by dropping every identifier, PII, and
leakage-prone column from the cleaned dataset:

| Dropped column | Reason |
|---|---|
| `ID Ticket` | Identifier, no predictive value |
| `Ticket Date` | Raw date not directly usable — replaced with `ticket_month` and `ticket_dayofweek` |
| `Employee ID`, `Agent ID` | Identifiers — `Agent ID`'s presence/absence is instead captured as `agent_assigned` |
| `Full Name`, `Email` | PII / identifiers |
| `Year/Month/Day of Birth` | Superseded by the already-engineered `agent_age` |
| `Severity`, `Priority` (raw text) | Superseded by the already-ordinal-encoded `severity_level` / `priority_level` from Part 1 |
| **`Resolution Time (Days)`** | **This is `y_reg` itself** — including it in `X` would let the regression model "predict" its own target, and since `y_clf` is directly derived from it, it would be equally fatal leakage for the classifier |
| **`Satisfaction Rate`** | **Temporal leakage** — a customer only submits a satisfaction rating *after* a ticket is resolved/closed. Using it to predict resolution time or SLA breach — both determined at-or-before closure — would let the model see into its own future. Excluded entirely from `X`, not just handled carefully. |

Final `X`: `priority_level`, `severity_level`, `agent_age`,
`ticket_month`, `ticket_dayofweek`, `agent_assigned`, plus one-hot columns
for `Request Category` and `Issue Type` — **10 features, 97,498 rows.**

---

## Task 2 — Categorical encoding

**Ordinal columns (natural order) — already label-encoded in Part 1:**
`priority_level` (0=Unassigned … 3=High) and `severity_level`
(0=Unclassified … 4=Urgent) were extracted directly from the text-ordinal
`Priority`/`Severity` columns back in Part 1's dtype-correction step. That
integer coding already preserves the natural order (Low < Normal < High
etc.), so no additional label-encoding step was needed here — they're
reused as-is, with their remaining nulls (6,824 in `priority_level`, from
not-yet-triaged tickets) filled with the median (2.0).

**Nominal columns (no natural order) — one-hot encoded:**
`Request Category` (Hardware/Login Access/Software/System) and
`Issue Type` (IT Request/IT Error) have no inherent ranking — "Software"
isn't more or less than "Hardware" in any numeric sense. These were
one-hot encoded with `pd.get_dummies(drop_first=True)`.

**Why one-hot avoids the false-ordinal problem that label encoding would
introduce:** if `Request Category` were label-encoded instead (e.g.
Hardware=0, Login Access=1, Software=2, System=3), a linear or logistic
model would treat that as a genuine numeric scale — implying "System" is
literally "3 units more" than "Hardware," and that the distance from
Hardware→Login Access equals the distance from Software→System. Neither
of those numeric relationships means anything for category labels; the
model would be fitting to an artifact of arbitrary encoding order rather
than real structure. One-hot encoding instead gives each category its
own independent 0/1 flag, so the model can learn a separate effect for
each category without assuming any ordering between them. `agent_age` and
its 6,824 remaining nulls (unassigned tickets) also got a median fill
(35.0) at this stage, consistent with the same imputation approach used
throughout.

---

## Task 3 — Leak-free split and scaling

```python
X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = train_test_split(
    X, y_reg, y_clf, test_size=0.2, random_state=42
)
scaler = StandardScaler()
scaler.fit(X_train)                      # fit ONLY on training data
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

**Why fitting the scaler on the full dataset would be data leakage:**
`StandardScaler` computes each feature's mean and standard deviation to
standardize it. If those statistics were computed across the *combined*
train+test data, the training process would be implicitly informed by
the test set's distribution (its mean, its spread) before the model ever
"sees" it in the traditional sense — the test set is supposed to simulate
genuinely unseen future data, and future data's statistics aren't
available at training time in a real deployment. Fitting only on
`X_train` and then applying that same fitted transform to `X_test`
keeps the test set truly held out, so the final evaluation metrics
reflect how the model would actually perform on new tickets.

`X_train`: 77,998 rows. `X_test`: 19,500 rows.

---

## Task 4 — Regression: Linear Regression vs Ridge

| Model | MSE | R² |
|---|---|---|
| Linear Regression | 9.5538 | **0.5058** |
| Ridge (alpha=1.0) | 9.5538 | 0.5058 |

**Top 3 features by absolute coefficient value** (on standardized
features, so coefficients are directly comparable):

| Feature | Coefficient |
|---|---|
| `Request Category_Login Access` | **-3.342** |
| `Request Category_Software` | -0.954 |
| `priority_level` | -0.835 |

**Interpreting a large coefficient:** because features were scaled with
`StandardScaler` before fitting, each coefficient represents "how many
days the predicted resolution time changes for a one-standard-deviation
increase in that feature, holding everything else constant." The largest
coefficient, `Request Category_Login Access` (-3.34), means: relative to
the reference category absorbed into the intercept (Hardware, since it
was dropped by `drop_first=True`), being a Login Access ticket is
associated with a predicted resolution time about **3.34 days lower** —
consistent with the near-instant resolution of login/access issues found
throughout Part 1. A large **negative** coefficient means that feature
pushes the prediction down (faster resolution); a large **positive**
coefficient (like `Issue Type_IT Request`, +0.83) means that feature
pushes the prediction up (slower resolution) — IT Requests apparently
take longer on average than IT Errors, holding category and priority
constant.

**Ridge vs OLS — why they came out virtually identical here:** Ridge
regression adds an L2 penalty (`alpha` controls its strength) that
shrinks coefficients toward zero to reduce variance, which matters most
when features are highly correlated (multicollinear) or when coefficients
are large and unstable. In this dataset, the standardized OLS
coefficients are already modest in size (the largest is ~3.3) and the
one-hot/ordinal features aren't strongly collinear with each other, so
there's very little for `alpha=1.0` to meaningfully shrink — the two
models land on nearly the same solution. Ridge's effect would become much
more visible at a higher `alpha` (e.g. 50 or 100), or on a dataset with
more collinear features.

---

## Task 5a — Classification: Logistic Regression

**Class balance check:** `y_clf_train.value_counts(normalize=True)` →
70.32% No-Breach / **29.68% SLA Breach**. Since the minority class is
below 35%, imbalance handling is required.

**Chosen method: `class_weight='balanced'`.** This reweights the loss
function inversely proportional to class frequency, directly countering
the imbalance without generating synthetic samples the way SMOTE would.
It keeps the training data itself untouched (easier to audit and
reproduce exactly), and is well-suited to a moderate imbalance like
~30/70 — SMOTE tends to earn its keep more clearly on more severe
imbalances (e.g. 95/5), where synthesizing minority examples adds real
information rather than mostly interpolating between already-plentiful
points.

**Confusion matrix** (rows = actual, columns = predicted):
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
| **Accuracy** | | | **0.71** |

**ROC / AUC:**
![ROC Curve](plots/roc_curve_baseline.png)

**AUC = 0.834.**

**(a) Precision and Recall formulas:**
- Precision = TP / (TP + FP)
- Recall = TP / (TP + FN)

**(b) Which metric matters more here, and why:** **Recall** is more
important for this task. A false negative — predicting "No Breach" for a
ticket that actually *does* breach SLA — means the support team never
gets an early warning and the ticket silently blows past its deadline
with no intervention. A false positive — flagging a ticket as at-risk
that ends up resolving on time — just costs a bit of unnecessary
attention from an agent, which is far cheaper than a silently missed
SLA and an upset client. That's exactly why `class_weight='balanced'`
was chosen: it pushes the model to catch more true breaches (recall 0.89
for the breach class) at the cost of some precision (0.51) — the right
trade-off given the relative costs here.

**(c) What AUC = 0.834 means:** AUC is the probability that the model
ranks a randomly chosen actual-breach ticket higher (more likely to
breach) than a randomly chosen actual-non-breach ticket. An AUC of 0.834
means the model separates the two classes quite well — meaningfully
better than random guessing (AUC = 0.5) and approaching what's generally
considered "good" discriminative performance (0.8–0.9), even though this
is a fairly simple linear model on a modest feature set.

---

## Task 5b — Decision-threshold sensitivity

| Threshold | Precision | Recall | F1 |
|---|---|---|---|
| 0.30 | 0.458 | 0.974 | 0.623 |
| 0.40 | 0.474 | 0.946 | 0.632 |
| **0.50** | **0.513** | **0.885** | **0.650** |
| 0.60 | 0.565 | 0.738 | 0.640 |
| 0.70 | 0.615 | 0.514 | 0.560 |

**(a) Precision/Recall formulas:** same as above — Precision = TP /
(TP + FP), Recall = TP / (TP + FN).

**(b) Threshold maximizing F1:** **0.50** (F1 = 0.650) — conveniently,
this is also the model's default threshold, so no adjustment was needed
to hit the F1-optimal point on this particular dataset.

**(c) Which metric matters more for this task:** as established in Task
5a, **recall** — missing a real SLA breach is costlier than a false
alarm, so the business should generally be willing to trade some
precision for higher recall.

**(d) Would you raise or lower the threshold, and what's the cost?**
Given that recall matters more, I'd **lower** the threshold slightly —
e.g. to 0.40 or 0.30 — to catch more true breaches (recall climbs to
0.946 at 0.40, 0.974 at 0.30). **The cost** is a real drop in precision
(down to 0.474 at 0.40, 0.458 at 0.30): more tickets get flagged as
"at risk" that don't actually breach, meaning agents spend more attention
on false alarms. That's a reasonable trade for an early-warning system
where the whole point is to over-flag slightly rather than let a real
breach slip through silently — but it's a genuine cost, not a free lunch,
and would need buy-in from whoever's staffing the response to those
flags.

---

## Task 6 — Regularization experiment

| Model | Precision | Recall | AUC |
|---|---|---|---|
| C=1.0 (baseline) | 0.5131 | 0.8852 | 0.8343 |
| C=0.01 (strong L2) | 0.5130 | 0.8842 | 0.8346 |

**What `C` controls, and what happened here:** in `sklearn`'s
`LogisticRegression`, `C` is the **inverse** of regularization strength —
smaller `C` means *stronger* L2 regularization (more shrinkage pulling
coefficients toward zero), while larger `C` means weaker regularization
(coefficients are freer to fit the training data closely). Dropping `C`
from 1.0 to 0.01 applies much heavier shrinkage. **In this case,
performance barely moved** — precision, recall, and AUC are essentially
identical between the two models (differences in the third decimal
place). This mirrors the Ridge-vs-OLS finding in Task 4: this dataset's
signal is concentrated in a small number of features with genuinely
strong, well-separated effects (`Request Category`, `priority_level`)
rather than being spread thin across many collinear or noisy features, so
there's little overfitting for stronger regularization to fix — the
model was already well-behaved at `C=1.0`.

---

## Task 7 — Bootstrap confidence interval for AUC difference

500 bootstrap resamples of the test set (`np.random.choice` with
replacement), computing `AUC(C=1.0) - AUC(C=0.01)` on each resample:

- **Mean AUC difference:** -0.0003
- **95% CI (2.5th–97.5th percentile):** [-0.0005, -0.0000]
- **Does the interval exclude zero?** **Yes.**

**Interpretation:** technically, the 95% confidence interval excludes
zero, meaning the small difference between the two models is
*statistically* consistent across resamples of the test set rather than
pure noise — with 19,500 test examples, even a tiny, consistent effect
can produce a narrow interval that doesn't cross zero. **But the
practical size of that difference is negligible** (three-hundredths of a
percentage point of AUC, and in the *opposite* direction from what might
be expected — the strongly-regularized C=0.01 model is marginally
*better*, not worse). In plain terms: statistically detectable ≠
practically meaningful here. I would not recommend choosing between
these two models based on this difference — I'd pick whichever `C` value
generalizes better on genuinely new data over time, or simply default to
the standard `C=1.0` unless there's a specific reason (e.g. concerns
about overfitting on a much smaller future dataset) to prefer stronger
regularization.

---

## Files in this repository

- `train_model.ipynb` — standalone script with all Part 2 tasks
- `cleaned_data.csv` — input, produced by Part 1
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

Open:

```
train_model.ipynb
```

### 5. Run all cells

Run the notebook from the first cell to the last to train the models, evaluate them, and generate the output files.
