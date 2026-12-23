# Movie Ratings Prediction & Insights
**CS 307 — Data Analysis: Final Project Report (Fall 2026)**

From raw TMDB metadata to tested statistical insights and predictive modeling of movie ratings.

## Executive Summary

This report follows the TMDB Movies Metadata Dataset from raw ingestion (45,466 records) through data wrangling, exploratory analysis, feature engineering, leakage-free feature selection, probability and hypothesis testing, principal component analysis (PCA), and regression modeling. After cleaning and filtering for released films with complete financial records and `vote_count >= 50`, 4,352 movies remain with 19 cleaned columns and 43 engineered columns.

| Raw Films | Cleaned Films | Engineered Columns | Selected Features | Pairwise Tests | Significant (Holm) |
|---|---|---|---|---|---|
| 45,466 | 4,352 | 43 | 10 (7 Pre / 3 Post) | 136 | 90 (66%) |

## 1. Problem Definition

### 1.1 Background
In the film industry, predicting audience reception and understanding what drives movie ratings is a complex challenge. Studios and producers invest substantial resources without clear quantitative evidence of whether higher budgets, specific genres, runtime, or franchise membership translate into higher audience ratings. Raw movie metadata also suffers from severe financial skewness, missing records, multi-label genre structures, and post-release data leakage, which makes direct statistical modeling unreliable without structured preprocessing.

### 1.2 Problem Statement
The project aims to clean, analyze, engineer features from, statistically test, and model the TMDB Movies Metadata Dataset in order to determine which movie attributes move with audience ratings (`vote_average`), which differences between genres survive formal statistical testing, and how accurately ratings can be predicted without data leakage.

### 1.3 Objectives
1. Identify which movie attributes have statistically significant relationships with audience ratings.
2. Compare rating distributions and acclaim probabilities across genres and budget tiers.
3. Reduce the dimensionality of financial and popularity variables using PCA to uncover underlying structure.
4. Build reproducible, leakage-free regression models for pre-release and post-release scenarios.

### 1.4 Scope & Assumptions
- The unit of analysis is a single released film with complete budget and revenue data and at least 50 votes (4,352 movies).
- Ratings reflect TMDB user votes rather than a controlled sample; filtering `vote_count >= 50` stabilizes averages.
- Movies span 1915 to 2017, dominated by recent releases (1,484 from the 2000s and 1,402 from the 2010s).
- Financial figures are in nominal dollars without inflation adjustment.

## 2. Literature Review

Prior work on film metadata has generally modelled either revenue or audience rating, and only rarely both. Sun (2018) uses TMDB metadata and fits per-genre linear regressions of revenue on budget and director rating, deliberately excluding post-release signals such as vote count and online rating; predictive power varies widely by genre, with R² of 0.53–0.58 for adventure, family, fantasy, action and science fiction but only 0.06 for horror. Wasserman et al. (2015) reach a related conclusion from IMDb data: vote counts correlate strongly with budget and box-office gross, but not with average user rating, which indicates that popularity and perceived quality are separate dimensions.

Genre has also been treated as a source of structure rather than a nuisance variable. Gupta et al. (2025) apply one-hot encoding, PCA and genre-specific MLP regressors to 950 films and use ANOVA and t-tests to validate differences between genres; genre-specific models differ sharply in accuracy, which suggests that pooling all films into a single rating model hides real structure. Mangolin et al. (2022) make the same point from the labelling side, treating genre as an 18-label multi-label problem over 152,622 TMDb titles.

This project differs in two ways. First, it separates pre-release production features from post-release market indicators, so the pre-release model is not evaluated with information that would not exist at prediction time. Second, it validates group differences with Welch's t-tests corrected with the Holm-Bonferroni procedure, alongside effect sizes.

## 3. Flowchart Diagram with Steps

```mermaid
flowchart TD
    A["1. Data Acquisition"] --> B["2. Data Cleaning & Wrangling"]
    B --> C["3. Exploratory Data Analysis"]
    C --> D["4. Feature Engineering"]
    D --> E["5. Feature Selection & Correlation"]
    E --> F["6. Probability & Hypothesis Testing"]
    F --> G["7. PCA & Dimensionality Reduction"]
    G --> H["8. Regression Model"]
    H --> I["9. Insights & Reporting"]
```

*Figure 1. End-to-end analytical workflow across nine stages.*

| Step | Workflow Stage | Input / Output | Key Methods |
|---|---|---|---|
| 1 | Data Acquisition | movies_metadata.csv (45,466) | Kaggle download, Pandas inspection |
| 2 | Data Cleaning & Wrangling | final_movies_dataset.csv (4,352 × 19) | Duplicates, nulls, IQR outlier flags |
| 3 | Exploratory Data Analysis | Plots and summary tables | Univariate and bivariate statistics, heatmaps |
| 4 | Feature Engineering | movies_features.csv (4,352 × 43) | Dates, ROI, multi-hot genres, log transforms |
| 5 | Feature Selection & Correlation | Top 10 features (7 pre / 3 post) | Pearson matrix, SelectKBest on training split |
| 6 | Probability & Hypothesis Testing | hypothesis_testing_results.csv | Conditional probability, Welch t-tests, Holm correction |
| 7 | PCA | Explained variance and 2D scatter | StandardScaler, PCA loadings |
| 8 | Regression Model | Pre- and post-release models | Linear Regression, Random Forest |
| 9 | Insights & Reporting | Final report and presentation | Synthesis, limitations, conclusions |

## 4. Data Wrangling

The dataset was downloaded from Kaggle and loaded with Pandas. Initial inspection checked row and column counts, data types, statistical summaries, missing values, and duplicate records.

### 4.1 Cleaning & Filtering Operations
- **Duplicates:** removed duplicate rows and duplicate movie IDs, keeping the first occurrence.
- **Missing and invalid values:** converted `release_date` to datetime; removed records missing release date, original language, budget, or revenue; replaced budget and revenue values below 1,000 with NaN; replaced zero runtimes with NaN and imputed them with the median.
- **Quality filtering:** kept only released movies with non-empty genres and `vote_count >= 50`.
- **Indicator creation:** added `is_in_collection` for franchise membership.
- **Column pruning:** removed homepage, tagline, poster_path, overview, video, imdb_id, status, and belongs_to_collection.
- **Outlier detection (IQR):** flagged values outside Q1 − 1.5 × IQR and Q3 + 1.5 × IQR in `budget_outlier` and `revenue_outlier` instead of deleting valid blockbusters.

### 4.2 Final Cleaned Dataset Summary

| Metric | Result |
|---|---|
| Rows | 4,352 |
| Columns | 19 |
| Duplicate movie IDs | 0 |
| Missing values (including runtime) | 0 |
| Budget outliers flagged | 283 |
| Revenue outliers flagged | 419 |

The cleaned data was exported as `final_movies_dataset.csv`.

## 5. Exploratory Data Analysis (EDA)

EDA was performed on the 4,352 cleaned movies using Pandas, NumPy, Matplotlib, Seaborn, and ast.

### 5.1 Univariate Analysis

| Feature | Mean | Median | Distribution Pattern |
|---|---|---|---|
| vote_average | 6.37 | 6.40 | Concentrated in the middle-to-high range |
| budget | $36.63M | $22.00M | Strongly right-skewed with high-budget outliers |
| revenue | $109.63M | $45.79M | Strongly right-skewed; few blockbusters dominate |
| runtime | 110 min | 106 min | Centered around 100–120 minutes with outliers |
| popularity | 11.42 | 9.50 | Most films low; extreme upper tail |

![Distribution of audience ratings](figures/fig2_ratings.png)

*Figure 2. Distribution of audience ratings across 4,352 films.*

The distribution is narrow and close to symmetric: the 6.0–6.9 band holds 44% of the films, 80% fall between 5.5 and 7.5, and the mean sits within 0.03 of the median. Ratings below 5.0 (199 films) or above 8.0 (51 films) are rare, so `vote_average` offers limited spread for modeling.

### 5.2 Bivariate Analysis & Genre Comparison

Expanding multi-label genres with `explode()` (genres with at least 30 films) revealed clear differences: History has the highest average rating (6.89) and Horror the lowest (5.90). Drama is the most common genre, followed by Comedy and Thriller.

| Variable Pair | Correlation (r) | Interpretation |
|---|---|---|
| budget vs. revenue | 0.716 | Strong positive association |
| runtime vs. vote_average | 0.370 | Strongest positive numerical predictor of rating |
| revenue vs. vote_average | 0.147 | Weak positive association |
| popularity vs. vote_average | 0.134 | Weak positive association |
| budget vs. vote_average | -0.073 | Very weak negative; higher budget does not guarantee higher rating |

## 6. Feature Engineering & Selection

### 6.1 Feature Engineering (movies_features.csv: 4,352 × 43)

Thirty new columns were engineered, retaining 13 original columns and dropping 6 (genres, original_title, production_companies, production_countries, spoken_languages, adult). 1,092 movies lost money; median ROI is 1.29 (maximum 12,889; skewness 57.65, reduced to -1.0 with `log_roi`).

| Feature | Definition / Calculation | Purpose |
|---|---|---|
| release_year, release_decade | From release_date | Temporal trends |
| profit, roi, log_roi | revenue − budget; profit / budget; log(revenue / budget) | Financial return and skew reduction |
| genres_clean, primary_genre, genre_count | Parsed with ast.literal_eval (average 2.66 genres per film) | Readable text, testing, complexity |
| 19 genre_* columns | Multi-hot 0/1 encoding | Modeling and correlation |
| budget_category | Low ≤ $12.5M (1,458); Medium ≤ $35M (1,448); High > $35M (1,446) | Budget tier comparisons |
| log_budget, log_revenue | log(1 + value); skewness 2.28 → -1.08 and 4.11 → -1.23 | Stabilize money columns |

### 6.2 Correlation Analysis & Feature Selection

On the positive side, runtime (0.37), vote_count (0.33), genre_Drama (0.31), and log_roi (0.27) lead. On the negative side are release_year and release_decade (-0.27), genre_Horror (-0.21), log_budget (-0.19), genre_Comedy and genre_Action (-0.15); raw budget is near zero (-0.07). Revenue and profit are almost identical (0.98).

![Correlation matrix](figures/fig3_correlation.png)

*Figure 3. Pearson correlation matrix for vote_average, numeric features, and selected genre flags.*

The financial block is collinear (vote_count vs. revenue 0.76; budget vs. revenue 0.72), which is why only one raw financial measure is carried into the models.

To prevent data leakage, the data was split into 80% training and 20% testing (`random_state = 42`), and SelectKBest (`f_regression`, k = 10) was fitted only on the training set.

| Rank | Selected Feature | F-Score | Availability |
|---|---|---|---|
| 1 | runtime | 582.3 | Pre-release |
| 2 | genre_Drama | 389.8 | Pre-release |
| 3 | log_roi | 264.9 | Post-release |
| 4 | release_year | 262.9 | Pre-release |
| 5 | genre_Horror | 177.0 | Pre-release |
| 6 | popularity | 90.7 | Post-release |
| 7 | genre_Comedy | 85.1 | Pre-release |
| 8 | revenue | 76.4 | Post-release |
| 9 | genre_Action | 75.8 | Pre-release |
| 10 | genre_History | 59.6 | Pre-release |

**Excluded:** vote_count (post-release count), profit (0.98 with revenue), roi (extreme skew, replaced by log_roi), release_decade (0.98 with release_year), and log_budget / log_revenue (raw versions used in selection).

## 7. Probability & Hypothesis Testing

### 7.1 Conditional Probability

A high-rated movie is `vote_average >= 7.0`: 1,116 of 4,352 films, so P(High Rating) = 25.64%.

- **Genres:** the highest conditional probabilities are Western (50.7%), History (49.7%), and War (48.2%), followed by Drama (36.5%). Action (17.4%) and Comedy (16.7%) are below the baseline, and Horror is lowest (11.4%).
- **Profitability:** profitable films (profit ≥ 0; 3,260 films) are more often highly rated (29.7%) than unprofitable ones (13.6%; 1,092 films).
- **Budget:** low-budget films are highly rated more often (36.1%) than medium (21.8%) and high-budget films (19.0%). High-budget films average 6.23.
- **Collections:** standalone films have a higher share of ratings ≥ 7.0 (27.5%) than franchise films (20.4%).

### 7.2 Pairwise Hypothesis Testing (Welch's t-test and Holm-Bonferroni)

Across 17 eligible genres (11,556 movie-genre pairs), all 136 pairwise comparisons were tested with two-tailed Welch t-tests (α = 0.05) and Holm-Bonferroni correction.

- **Significant:** 90 of 136 (66%); 46 were not significant.
- **Effect sizes (Cohen's d):** among the 90 significant pairs, 11 large, 28 medium, and 51 small.
- **Largest differences:** History vs. Horror (Δ = 0.99, adjusted p < 0.001, d = 1.26); War vs. Horror (Δ ≈ 0.92); Western vs. Horror (Δ ≈ 0.87). Also Drama vs. Comedy (Δ ≈ 0.47) and Drama vs. Thriller (Δ ≈ 0.43).
- **Non-significant example:** Action (6.170) vs. Comedy (6.190): t = -0.6282, raw p = 0.5299, adjusted p = 1.00, d = 0.02.

Results are exported as `hypothesis_testing_results.csv` and `genre_descriptive_statistics.csv`.

## 8. PCA & Insight Visualization

PCA was applied to 8 standardized features: log_budget, log_revenue, log_roi, runtime, popularity (log1p), vote_count (log1p), release_year, and genre_count. Rating and genre flags were excluded.

| Component | Explained (%) | Cumulative (%) | Interpretation (loadings) |
|---|---|---|---|
| PC1 | 35.8 | 35.8 | Size and popularity: log_revenue (0.525), vote_count (0.500), popularity (0.404), log_budget (0.398) |
| PC2 | 19.0 | 54.8 | ROI vs. budget and recency: log_roi (+0.644) vs. release_year (-0.568), log_budget (-0.459) |
| PC3 | 13.4 | 68.2 | Secondary structural variance |
| PC4 | 12.0 | 80.1 | Passes the 80% threshold |
| PC5–PC8 | 19.9 | 100.0 | PC8 = 0% because log_roi ≈ log_revenue − log_budget |

![PCA score plot](figures/fig4_pca.png)

*Figure 4. PCA score plot (PC1 vs. PC2), colored by rating band.*

Budget tiers shift along PC1 from low-budget (left) to high-budget (right), with considerable overlap. Ratings tend to rise with PC2 (older, lower-budget, high-ROI films) and, more weakly, with PC1. The separation is only partial because PCA is unsupervised.

## 9. Predictive Modeling & Evaluation

An 80/20 train-test split (3,481 train / 871 test; `random_state = 42`) was used for two scenarios.

| Scenario | Predictors | Use Case |
|---|---|---|
| A: Pre-release (7) | runtime, release_year, genre_Action, genre_Comedy, genre_Drama, genre_History, genre_Horror | Predict the rating before release |
| B: Post-release (10) | All 7 pre-release + popularity, revenue, log_roi | Explain ratings of released films |

Two models were compared, Multiple Linear Regression and Random Forest, using R² and MAE.

### 9.1 Model Evaluation Results

| Scenario | Model | R² (train) | R² (test) | MAE (test) |
|---|---|---|---|---|
| Pre-release | Linear Regression | 0.284 | **0.259** | **0.555** |
| Pre-release | Random Forest | 0.697 | 0.197 | 0.580 |
| Post-release | Linear Regression | 0.359 | 0.306 | 0.533 |
| Post-release | Random Forest | 0.878 | **0.411** | **0.488** |

- The best pre-release model is Linear Regression, explaining about 26% of the variation in ratings.
- Post-release information raises the best test R² to 0.411, but the Random Forest overfits (train 0.878 vs. test 0.411).
- The post-release model is for analysis only, not for forecasting before release.

## 10. Challenges, Limitations & Conclusion

### 10.1 Key Challenges & Resolutions
- **Financial skewness and zeros:** values below 1,000 treated as missing, zero runtimes median-imputed, outliers flagged, and log transforms applied.
- **Multi-label genres:** parsed with ast.literal_eval; genres with fewer than 30 films excluded from testing; Holm-Bonferroni applied across 136 tests.
- **Data leakage:** SelectKBest fitted only on the training split; pre- and post-release features separated.
- **Multicollinearity:** profit, release_decade, raw roi, and vote_count excluded.

### 10.2 Limitations
- Only films with budget, revenue, and at least 50 votes were kept (about 45,000 → 4,352), so results may not describe all movies.
- Genre groups overlap, so the tests do not meet strict independence.
- Money values are not adjusted for inflation.
- Factors such as story, cast, and marketing are not in the data.

### 10.3 Conclusion & Future Work
Runtime (r = 0.37, F = 582.3) is the strongest single continuous predictor of rating, while raw budget (r = -0.07) shows almost no linear relationship. 66% of genre comparisons are significant, led by History (6.893) over Horror (5.898) (d = 1.26). The best pre-release model reaches a test R² of 0.259 and the best post-release model 0.411, so ratings can be estimated only roughly. Future work: sentiment from overviews, director and cast history, inflation-adjusted financials, and Ridge, Lasso, and tuned Gradient Boosting models.

## 11. References

### 11.1 Dataset
- Rounak Banik (2017). *The Movies Dataset*. Kaggle. https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset

### 11.2 Libraries & Frameworks
- McKinney, W. (2010). Data structures for statistical computing in Python. *Proceedings of the 9th Python in Science Conference*, 56–61.
- Harris, C. R., et al. (2020). Array programming with NumPy. *Nature, 585*(7825), 357–362.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.
- Virtanen, P., et al. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. *Nature Methods, 17*(3), 261–272.
- Seabold, S., & Perktold, J. (2010). Statsmodels: Econometric and statistical modeling with Python. *Proceedings of the 9th Python in Science Conference*.
- Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science & Engineering, 9*(3), 90–95.
- Waskom, M. L. (2021). Seaborn: Statistical data visualization. *Journal of Open Source Software, 6*(60), 3021.

### 11.3 Statistical Methods
- Welch, B. L. (1947). The generalization of "Student's" problem when several different population variances are involved. *Biometrika, 34*(1–2), 28–35.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics, 6*(2), 65–70.
- Cohen, J. (1988). *Statistical Power Analysis for the Behavioral Sciences* (2nd ed.). Lawrence Erlbaum Associates.
- Jolliffe, I. T. (2002). *Principal Component Analysis* (2nd ed.). Springer.

### 11.4 Literature
- Gupta, S., Adhikari, U., Varshney, S., & Choudhury, T. (2025). Computational analysis of genre effects on movie ratings using MLP algorithms. *Journal of Computer Science, 21*(4), 905–917. https://doi.org/10.3844/jcssp.2025.905.917
- Mangolin, R. B., Pereira, R. M., Britto, A. S., Silla, C. N., Feltrim, V. D., Bertolini, D., & Costa, Y. M. G. (2022). A multimodal approach for multi-label movie genre classification. *Multimedia Tools and Applications, 81*(14), 19071–19096. https://doi.org/10.1007/s11042-020-10086-2
- Sun, L. (2018). Predict movie revenue with movie meta-data. *Proceedings of Student Research and Creative Inquiry Day, 2*. https://publish.tntech.edu/index.php/PSRCI/article/view/296
- Wasserman, M., Mukherjee, S., Scott, K., Zeng, X. H. T., Radicchi, F., & Amaral, L. A. N. (2015). Correlations between user voting data, budget, and box office for films in the Internet Movie Database. *Journal of the Association for Information Science and Technology, 66*(4), 858–868. https://doi.org/10.1002/asi.23213

## 12. Appendix: Deliverables

| File | Scope | Description |
|---|---|---|
| final_movies_dataset.csv | 4,352 × 19 | Cleaned dataset with IQR outlier flags |
| movies_features.csv | 4,352 × 43 | Feature-engineered dataset |
| hypothesis_testing_results.csv | 136 comparisons | Welch results, adjusted p-values, Cohen's d |
| genre_descriptive_statistics.csv | 17 genres | Count, mean, SD, min, max |

**Final Colab notebook:** [PASTE FINAL NOTEBOOK LINK HERE]
