# Hotel Search Ranking: Learning to Rank

![Python](https://img.shields.io/badge/python-3.7+-blue.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-LambdaMART-green.svg)
![Report](https://img.shields.io/badge/report-graded%209%2F10-brightgreen.svg)

Ranking hotels in Expedia search results so that the hotels a user is most likely to book come first. This was a group project in the *Data Mining Techniques* course at Vrije Universiteit Amsterdam, 2022.

**Result:** an XGBoost LambdaMART ranker scored **NDCG@5 = 0.392** on the course's Kaggle competition (hidden test set), ahead of gradient boosting (0.346) and random forest (0.322).

📄 **[Read the full report (PDF, graded 9/10)](assignment-2/DMT-2022-assignment-2-report.pdf)**

---

## Problem

Each search returns a list of hotels. The goal is to order every list so that booked hotels come first, then clicked hotels, then the rest. Quality is measured with **NDCG@5**, which rewards placing relevant hotels in the top five positions.

Relevance labels: **5** = booked, **1** = clicked but not booked, **0** = neither.

## Data

- Expedia search logs from November 2012 to June 2013: **4.96 million search–hotel rows** from 199,795 searches and 129,113 hotels, with 54 features covering the search query, hotel characteristics, user history and competitor prices. The test set is the same size.
- The data is heavily imbalanced: 2.8% of rows are bookings and 4.5% are clicks.
- About 7,800 hotels appear only in the test set, so features built from a hotel's past performance have to avoid leakage.
- The data comes from Expedia's [ICDM 2013 Kaggle competition](https://www.kaggle.com/c/expedia-personalized-sort). It is too large for this repository and is not included.

## Approach

| Notebook | What it does |
| :--- | :--- |
| [`assignment-2-EDA`](assignment-2/assignment-2-EDA.ipynb) | Exploration: missing values, price distributions, position bias, overlap of hotels between train and test |
| [`assignment-2`](assignment-2/assignment-2.ipynb) | Feature engineering, evaluation framework, model tuning and comparison |

**Missing values.** Missing review scores, location scores and distances turned out to predict fewer bookings, so they were filled with worst-case values. The eight competitor-price columns were merged into one feature: "is any competitor cheaper?"

**Feature engineering**
- **Price rank** of each hotel within its search.
- **Price change**: current price against the hotel's historical price (log difference).
- **Fit to the user's history**: the gap between the hotel's price and star rating and the user's past bookings.
- **Hotel quality**: how often a hotel is clicked or booked in other searches, computed with **K-fold target encoding** to prevent overfitting. This alone raised NDCG@5 from 0.356 to 0.365.

**Evaluation**
- NDCG@5 implemented from scratch, with unit tests.
- The training data was split 40 / 40 / 20, with the 20% used for hyperparameter tuning by **5-fold cross-validation grouped by search**. That way, every search is entirely in either training or validation.
- Cross-validation scores tracked the Kaggle scores closely.

**Models:** random forest and gradient boosting (pointwise regression on the relevance score), and an **XGBoost LambdaMART ranker** (pairwise), tuned for learning rate, tree depth and minimum child weight.

## Results

NDCG@5:

| Model | Cross-validation | Held-out test | Kaggle |
| :--- | ---: | ---: | ---: |
| Random forest | 0.324 | 0.328 | 0.322 |
| Gradient boosting | 0.341 | 0.346 | 0.346 |
| **XGBoost LambdaMART** | **0.375** | **0.383** | **0.392** |

The ranker, which learns from pairs of hotels within the same search, clearly beat the regression models. This matches what the top teams in the original Expedia competition found.

## Team

Clifton Roozendal, Boris Wolfson and Elisavet Karanikola, *Data Mining Techniques* 2022, Vrije Universiteit Amsterdam. Forked from the group's repository, [wolfbrr/DMT-2022-114](https://github.com/wolfbrr/DMT-2022-114).
