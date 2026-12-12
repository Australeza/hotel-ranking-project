# Hotel Search Ranking: Learning to Rank

![Python](https://img.shields.io/badge/python-3.7+-blue.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-XGBRanker-green.svg)

Ranking hotels in Expedia search results so that the hotels a user is most likely to book come first. This was a group project in the *Data Mining Techniques* course at Vrije Universiteit Amsterdam, 2022.

**Result:** a pairwise XGBoost ranker reaches **NDCG@5 = 0.38** on held-out searches.

---

## Problem

Each search returns a list of hotels. The goal is to order every list so that booked hotels come first, then clicked hotels, then the rest. Quality is measured with **NDCG@5**, which rewards placing relevant hotels in the top five positions.

Relevance labels: **5** = booked, **1** = clicked but not booked, **0** = neither.

## Data

- About **5 million search–hotel rows** for training and 5 million for testing, covering about 129,000 hotels and 55 columns: hotel features, search details, user history and competitor prices.
- The data is heavily imbalanced: 138,390 bookings and 83,489 clicks without a booking. That is about 1 booking in 36 rows.
- The data comes from Expedia, as used in the [ICDM 2013 "Personalize Expedia Hotel Searches" competition](https://www.kaggle.com/c/expedia-personalized-sort). It is too large for this repository and is not included.

## Approach

| Notebook | What it does |
| :--- | :--- |
| [`assignment-2-EDA`](assignment-2/assignment-2-EDA.ipynb) | Exploration: missing values, price distributions, overlap of hotels between train and test |
| [`assignment-2`](assignment-2/assignment-2.ipynb) | Feature engineering, evaluation framework, model tuning and comparison |

**Feature engineering**
- **Price rank within the search**, and how a hotel's price compares with the median price in its country and with the most expensive hotel in the same search.
- **Fit to the user's history**: the difference between the hotel's price and star rating and those the user booked before.
- **Competitor pricing**: whether a competitor offers the same hotel more cheaply.
- **Hotel popularity**: each hotel's average relevance from other searches, computed out-of-fold (K-fold target encoding grouped by search) so that a search's own outcome never leaks into its features.
- Missing values imputed with feature-specific defaults (for example, the lowest observed value for missing query-affinity scores).

**Evaluation**
- NDCG@5 implemented from scratch, with unit tests.
- **Grouped cross-validation** (`GroupKFold` on search ID): every search is entirely in either the training or the validation fold, so the model is always tested on searches it has never seen.

**Models**
- **XGBoost ranker** (`XGBRanker`, pairwise objective), tuned by grouped 5-fold cross-validation over learning rate, tree depth and minimum child weight.
- Pointwise alternatives: XGBoost regression, random forest and gradient boosting, predicting the relevance score directly.

## Results

| Model | NDCG@5 |
| :--- | ---: |
| **XGBRanker (pairwise), held-out validation** | **0.382** |
| XGBRanker, grouped 5-fold cross-validation during tuning | 0.375 |

Hyperparameter tuning made only small differences. Learning rates from 0.17 to 0.26 changed NDCG@5 by less than 0.001, and tree depths from 4 to 9 gave between 0.364 and 0.375. Deeper trees did worse.

## Team

Group 114, *Data Mining Techniques* 2022, Vrije Universiteit Amsterdam. Forked from the group's repository, [wolfbrr/DMT-2022-114](https://github.com/wolfbrr/DMT-2022-114).

