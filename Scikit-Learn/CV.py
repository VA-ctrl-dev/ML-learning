from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV, train_test_split, StratifiedKFold
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from scipy.stats import randint

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 'Pipeline' is a tool in scikit-learn which allow us to create a structured pipeline of model packed around algorithm tools like Standard Scaler, PCA, etc. 
pipe = Pipeline([
    ('scale', StandardScaler()),
    ('model', RandomForestClassifier(random_state=42))
])

parameters = {
    "model__n_estimators":randint(100,500),
    "model__max_depth":[None,5,10,20],
}

# Randomized Search CV searches for best model parameters through multiple fits on the splits from dataset by the StratifiedKFold. 
search = RandomizedSearchCV(
    pipe,
    parameters,
    n_iter=30,
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    scoring='f1',
    n_jobs=-1,
    random_state=42
)

search.fit(X_train, y_train)

print(search.best_params_)
print(search.best_score_)
