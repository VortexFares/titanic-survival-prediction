# Titanic Survival Prediction — Capstone Report

**Course:** ML, Deep Learning & NLP Applications
**Project:** Predicting Titanic passenger survival (binary classification)

---

## 1. Introduction

I chose the **Titanic** dataset because it is a clear, real-world example of binary
classification: each passenger either survived or did not, and we have simple facts
about them (age, sex, ticket class, fare, and so on) that we can use to predict the
outcome. It interested me because the question — *who was most likely to survive?* —
has a real historical answer that the data can reveal, and it let me practise the full
pipeline from raw data to a trained model without needing huge text processing.

## 2. Dataset Description

The dataset has **891 rows** and 8 columns I used as inputs: passenger class
(`pclass`), `sex`, `age`, number of siblings/spouses aboard (`sibsp`), number of
parents/children aboard (`parch`), `fare`, and port of embarkation (`embarked`). The
label is `survived` (1 = survived, 0 = did not).

The classes are **mildly imbalanced**: about **38% survived** and **62% did not**.
Because the split is uneven, I used **F1-score** as my main metric rather than plain
accuracy, since accuracy can look high just by guessing the majority class.

There were missing values in two places: `age` (177 missing) and `embarked` (2
missing). I filled `age` with the median age and `embarked` with the most common port.
I converted `sex` to 0/1 and turned `embarked` into numeric dummy columns, then scaled
all features so that columns like `fare` did not dominate columns like `age`. The
scaler was fitted on the training data only and then applied to the test data, to avoid
**data leakage**.

## 3. Models Used

I split the data 80% train / 20% test using `random_state=42` and `stratify` so both
sets kept the same survived/died proportion. I then trained three classical models and
reported all four metrics for each:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| K-Nearest Neighbours | 0.816 | 0.800 | 0.696 | **0.744** |
| Random Forest | 0.810 | 0.787 | 0.696 | 0.738 |
| Logistic Regression | 0.804 | 0.793 | 0.667 | 0.724 |

The best classical model was **K-Nearest Neighbours** (F1 = 0.744), very narrowly ahead
of Random Forest (0.738). I judged this on F1-score because of the class imbalance — all
three models were close on raw accuracy, so F1 was the fairer tie-breaker.

## 4. Neural Network

I built a neural network in Keras with two hidden Dense layers (16 and 8 neurons) using
**ReLU** activation, a **Dropout** layer (rate 0.3) to reduce overfitting, and a single
**Sigmoid** output neuron for the survival probability. I trained it for 50 epochs with
20% of the training data held back as a **validation set** so I could watch for
overfitting on the loss and accuracy curves.

The network reached a **final training accuracy of 0.821** and **validation accuracy of
0.797** — the two stayed close, which tells me the Dropout layer kept overfitting under
control. On the held-out test set it scored an F1 of 0.701 with notably high precision
(0.854) but lower recall (0.594): when it predicted "survived" it was usually right, but
it missed more of the actual survivors.

I also tried **one improvement** — a deeper network (32–16–8 neurons) with higher Dropout
(0.4). It produced essentially the same test F1 (0.701), which shows that adding capacity
does not automatically help on a small dataset.

## 5. Results & Comparison

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| K-Nearest Neighbours | 0.816 | 0.800 | 0.696 | **0.744** |
| Random Forest | 0.810 | 0.787 | 0.696 | 0.738 |
| Logistic Regression | 0.804 | 0.793 | 0.667 | 0.724 |
| Neural Network | 0.804 | 0.854 | 0.594 | 0.701 |

On this dataset the **classical models slightly beat the neural network** on F1-score,
and they trained almost instantly while the neural network took many epochs. This makes
sense: the Titanic dataset is small (under 900 rows) and the relationships in it are
fairly simple, so a heavy model has little extra to learn. The neural network's high
precision but low recall means it was "cautious" about predicting survival — useful to
know, but it cost it on the balanced F1 metric.

## 6. What I Learned

The biggest lesson was that **more complex models are not always better**. I expected
the neural network to win, but on small, clean tabular data a simple model like KNN or
Random Forest matched or beat it while training far faster. I also learned how much the
*preparation* matters — handling missing values, encoding categories, scaling features,
and especially fitting the scaler on the training data only so I did not leak test
information. Finally, working with an imbalanced dataset taught me why F1-score is a
better guide than accuracy when the classes are uneven.
