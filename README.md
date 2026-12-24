# Can you trust a LazyPredict leaderboard?

[![CI](https://github.com/piotr-druzdzel/LazyPredict-Evaluation/actions/workflows/ci.yml/badge.svg)](https://github.com/piotr-druzdzel/LazyPredict-Evaluation/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)

[LazyPredict](https://github.com/shankarpandala/lazypredict) fits dozens of scikit-learn models with their default settings on one train/test split, and ranks them. It is a fast first look at a dataset. This project puts its leaderboards to the test on two classic datasets, and shows what a leaderboard can and cannot tell you.

**In short:** on a small dataset, the order of a single leaderboard is mostly the luck of the split. Before reading it, check the data for duplicates and for a trivial structure, and judge every score by its spread across splits.

The analysis is in [one notebook](lazypredict_evaluation.ipynb).

## Findings

### 1. A perfect score can mean the task is trivial

![Scatter plot of age against the sodium-to-potassium ratio: every patient above 14.83 gets DrugY, every patient below gets another drug.](images/drug-rule.png)

On the drug dataset (200 patients, five drugs), six of 23 models reach 100% accuracy on the test set. That says nothing about the models. A single threshold on the sodium-to-potassium ratio identifies every patient on DrugY, and a decision tree with six leaves reproduces all 200 labels. In addition, 40 test patients are too few to separate models. The 95% confidence interval of 40 correct out of 40 runs from 91% to 100%, and 17 of the 23 models score inside it.

### 2. Duplicated rows inflate every score

![Dumbbell chart: mean R² over 20 splits with and without duplicates; every top model loses between 0.10 and 0.13.](images/duplicates.png)

The red-wine dataset contains 240 exact duplicates among its 1,599 rows. In the split of the original project, 64 of the 320 test wines have an identical twin in the training data. Without the duplicates every top model loses 0.10 to 0.13 of R²: about a quarter of each score came from wines the model had already seen. The original leaderboard's winner, ExtraTrees at R² 0.55, also had a lucky split. Over 20 random splits it averages 0.50 with the duplicates and 0.38 without.

### 3. The winner depends on the split

![Strip plot: R² of the top eight models on 20 random splits; the ranges overlap and six different models win at least once.](images/stability.png)

The same data, the same tool, only the random split changes. With the duplicates removed, six different models win at least once in 20 splits. One model's score moves by about ±0.04 between two splits, more than the top models differ from each other on average. Random forest's rank ranges from 1st to 21st.

### 4. Tuning reorders a leaderboard of defaults

![Dumbbell chart: default against tuned R² under nested cross-validation; gradient boosting gains 0.061, the others 0.003 to 0.013.](images/tuning.png)

The original README said that hyperparameter tuning "can change the performance drastically". Tested honestly, with nested cross-validation so that no score is measured on data the tuning has seen, the result is mixed:

- **Gradient boosting** gains 0.06 and moves from last to third. Its defaults do not suit this small dataset.
- **The forests and the support-vector model** gain between 0.003 and 0.013, far less than the noise between splits. Their defaults are already good.

After tuning, the four models end up within 0.03 of each other.

## What to do instead

1. **Look at the data before the leaderboard.** Check for duplicates and for rows shared by the training and test data, and check whether the task is trivial.
2. **Judge a score by its spread, not its decimals.** Rerun on several splits or use cross-validation, and treat models whose ranges overlap as equal. LazyPredict 0.4 now has a `cv=` option for this.
3. **Use the leaderboard as a shortlist.** Tune the few models that are consistently near the top, honestly (LazyPredict 0.4 also has `tune=`). Choose among them on speed, simplicity and interpretability as well as the score.

## Limits

- Both datasets are small and well known. On a large dataset the spread between splits shrinks, and a single leaderboard says more.
- Wine quality is an ordinal rating from 3 to 8. It is treated as a number here, as in the original project.
- The tuning budget is small: 15 candidates per model.
- LightGBM is left out. Its macOS build needs a system library (OpenMP), and leaving it out keeps the set of models identical on every machine. XGBoost, CatBoost and scikit-learn's gradient boosting cover the same family.

## Run it

You need [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked
make notebook     # about two minutes: 40 LazyPredict runs and the nested tuning
make ci           # lint (the notebook included), types and tests
```

Every chart in this README is written by the notebook, so it always matches the code and the data.

## Project structure

```
lazypredict_evaluation.ipynb   the analysis
src/lazyeval/evaluate.py       repeated leaderboards, their summary, leaked rows, Wilson interval
tests/                         tests of the helpers
data/                          the two datasets
images/                        the charts above, written by the notebook
```

## Data

- `data/Regression/wine-data.csv`: the red-wine part of the [Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) dataset (Cortez et al., 2009), from the UCI Machine Learning Repository.
- `data/Classification/drug-data.csv`: the small "drug200" teaching dataset that circulates on Kaggle. Its perfect separability suggests it was generated from rules.

## What changed since the 2022 version

The first version, written in December 2022, ran LazyPredict once per dataset and printed the leaderboards. A review four years later found:

| 2022 | Now |
|:---|:---|
| One split per dataset, and the ranking read as a result | Twenty splits, every score with its spread, and the number of wins per model |
| Six models at 100% on 40 test rows, not questioned | A confidence interval, and the rule behind the data |
| 240 duplicated wines and 64 leaked test rows, not noticed | Measured, removed, and their effect shown |
| "Tuning can change the performance drastically", asserted | Tested with nested cross-validation: true for one model in four |
| Two notebooks without conclusions | One notebook with findings, recommendations and limits |
| No list of dependencies, and LazyPredict pinned nowhere | A lockfile, tested helpers, CI that runs the notebook |

## License

The code is available under the MIT licence, see [`LICENSE`](LICENSE). The two datasets in [`data/`](data) are not covered by it; they keep the terms of their sources, listed under [Data](#data).
