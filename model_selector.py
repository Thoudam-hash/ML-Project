import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.svm import SVC, SVR

class AutoModelSelector:
    def __init__(self, problem_type='classification'):
        self.problem_type = problem_type
        self.best_model_name = None
        self.best_model = None
        self.best_score = -float('inf')
        self.results = {}
        
        # Define the competitive suite of baseline models
        if self.problem_type == 'classification':
            self.models = {
                'Logistic Regression': LogisticRegression(max_iter=1000),
                'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
                'Support Vector Machine': SVC(probability=True)
            }
            self.scoring_metric = 'accuracy'
        elif self.problem_type == 'regression':
            self.models = {
                'Linear Regression': LinearRegression(),
                'Random Forest Regressor': RandomForestRegressor(n_estimators=100, random_state=42),
                'Support Vector Regressor': SVR()
            }
            self.scoring_metric = 'r2' # R-squared for regression
        else:
            raise ValueError("problem_type must be 'classification' or 'regression'")

    def fit(self, X, y):
        """Evaluates multiple models using cross-validation and selects the champion."""
        print(f"--- Starting AutoML Selection ({self.problem_type}) ---")
        
        for name, model in self.models.items():
            # 5-fold cross-validation ensures the model generalizes well
            scores = cross_val_score(model, X, y, cv=5, scoring=self.scoring_metric)
            mean_score = scores.mean()
            self.results[name] = mean_score
            
            print(f"Evaluated {name} | CV Score ({self.scoring_metric}): {mean_score:.4f}")
            
            # Track the highest performing model
            if mean_score > self.best_score:
                self.best_score = mean_score
                self.best_model_name = name
                self.best_model = model

        print(f"\n>> Champion Model Selected: {self.best_model_name} (Score: {self.best_score:.4f})")
        
        # Train the champion model on the entire dataset for deployment
        self.best_model.fit(X, y)
        return self

    def predict(self, X):
        """Generates predictions using the champion model."""
        if self.best_model is None:
            raise Exception("The model hasn't been trained yet. Call fit() first.")
        return self.best_model.predict(X)
        
    def get_model_summary(self):
        """Returns the analytical intelligence gathered during training."""
        return {
            'best_model': self.best_model_name,
            'best_score': self.best_score,
            'all_scores': self.results
        }