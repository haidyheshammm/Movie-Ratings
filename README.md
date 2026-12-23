# Movie Ratings Prediction & Insights

A team data analysis project that follows the full workflow on a real-world movie dataset: data cleaning, exploratory data analysis, feature engineering, feature selection, probability analysis, hypothesis testing, PCA, and a rating prediction model, with a small GUI on top.

## Dataset

[The Movies Dataset](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset) from Kaggle (`movies_metadata.csv`, about 45,000 movies). After cleaning, **4,352 movies** remain: released movies with a reliable rating (at least 50 votes) and a known budget and revenue.

## Project workflow

| Stage | Part | Output |
|---|---|---|
| 1 | Data Acquisition & Cleaning | Cleaned dataset |
| 2 | Exploratory Data Analysis | Visualizations and key findings |
| 3 | Feature Engineering | `movies_features.csv` (43 columns) |
| 4 | Feature Selection & Correlation Analysis | Selected features |
| 5 | Probability Analysis & Hypothesis Testing | Probabilities and test results |
| 6 | PCA & Dimensionality Reduction | Components and visualizations |
| 7 | Regression Model & Final Documentation | Prediction model, notebook, report |

## Key findings

- **Ratings** cluster between about 6 and 7 (average 6.37).
- **Correlations:** runtime has the strongest link to rating (0.37), budget almost none (-0.07), and budget and revenue are strongly related (0.72).
- **Probability:** 25.64% of movies are highly rated (7.0 or more). Western (50.7%), History (49.7%), and War (48.2%) are the highest, and Horror (11.4%) is the lowest.
- **Hypothesis testing:** across 17 genres, 136 Welch's t-tests (Holm-Bonferroni corrected) show that 90 pairs (66%) differ significantly. The largest gap is History (6.89) vs Horror (5.90), but most effects are small to medium.
- **PCA:** two components explain about 55% of the variance. PC1 reflects movie size and popularity, and PC2 mostly reflects release year. Ratings form no sharp clusters.
- **Prediction:** using only pre-release information (runtime, release year, genres), the best model reaches R² of about 0.26 and an error of about 0.55 rating points. Adding post-release information (popularity, revenue, ROI), a Random Forest reaches R² of 0.41 and an error of 0.49, but it overfits (train R² 0.88).

## GUI

[An interactive movie rating predictor in the `GUI/` folder: the user chooses runtime, release year, and genres, and the interface shows an estimated rating from the pre-release model.]

## Repository structure

```
Movie-Ratings/
├── Data/        [the datasets used: raw, cleaned, and feature-engineered files]
├── Notebooks/   Jupyter notebooks of the analysis
├── GUI/         The rating predictor interface
├── docs/        Final_report.md
└── README.md
```

## How to run

1. Open the notebook from `Notebooks/` in Google Colab.
2. Upload `movies_metadata.csv` (from `Data/`) to Colab's file panel.
3. Run **Runtime, then Restart and run all**. The notebook creates the cleaned data and the feature file as it runs.
4. [How to run the GUI, for example: run the last cell of the notebook.]

Libraries: Python 3, pandas, NumPy, Matplotlib, Seaborn, SciPy, and scikit-learn (all available in Colab).

## Report

The full report is in [`docs/Final_report.md`](docs/Final_report.md).

## Limitations

- `vote_average` is a crowd average, and some movies have few votes.
- The data is a single snapshot, and the early decades have very few movies.
- Genre groups overlap, because most movies have several genres.
- The model explains only part of the rating differences, so predictions are rough estimates.
- 
## Live Demo
You can try the Movie Ratings Prediction GUI here:
[Movie Ratings Streamlit App](https://movie-ratings-5cjkwkairsfgtcunffcign.streamlit.app/)
