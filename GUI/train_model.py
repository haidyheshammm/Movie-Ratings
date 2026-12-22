import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("movies_features.csv")

target = "vote_average"
pre_release_features = [
    "runtime", "release_year",
    "genre_Action", "genre_Comedy", "genre_Drama",
    "genre_History", "genre_Horror"
]
post_release_features = pre_release_features + [
    "popularity", "revenue", "log_roi"
]

required_cols = [target] + post_release_features
model_df = df[required_cols].replace([np.inf, -np.inf], np.nan).dropna().copy()
y = model_df[target]

# Train & save Pre-release models
X_pre = model_df[pre_release_features].astype(float)
X_tr_p, X_te_p, y_tr_p, y_te_p = train_test_split(X_pre, y, test_size=0.2, random_state=42)

pre_model = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1)
pre_model.fit(X_tr_p, y_tr_p)
pre_mae = mean_absolute_error(y_te_p, pre_model.predict(X_te_p))
pre_r2 = r2_score(y_te_p, pre_model.predict(X_te_p))

# Train & save Post-release models
X_post = model_df[post_release_features].astype(float)
X_tr_o, X_te_o, y_tr_o, y_te_o = train_test_split(X_post, y, test_size=0.2, random_state=42)

post_model = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1)
post_model.fit(X_tr_o, y_tr_o)
post_mae = mean_absolute_error(y_te_o, post_model.predict(X_te_o))
post_r2 = r2_score(y_te_o, post_model.predict(X_te_o))

# Save bundle
artifacts = {
    "pre_model": pre_model,
    "post_model": post_model,
    "pre_features": pre_release_features,
    "post_features": post_release_features,
    "pre_mae": pre_mae,
    "pre_r2": pre_r2,
    "post_mae": post_mae,
    "post_r2": post_r2,
}
joblib.dump(artifacts, "movie_rating_models.pkl")
print("Models saved successfully to movie_rating_models.pkl!")