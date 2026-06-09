import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

class AutoPreprocessor:
    def __init__(self, target_column, scaling_method='standard'):
        self.target_column = target_column
        self.scaling_method = scaling_method
        self.num_imputer = SimpleImputer(strategy='median')
        self.cat_imputer = SimpleImputer(strategy='most_frequent')
        self.encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        
        if scaling_method == 'standard':
            self.scaler = StandardScaler()
        elif scaling_method == 'minmax':
            self.scaler = MinMaxScaler()
        else:
            self.scaler = None
            
        self.numerical_cols = []
        self.categorical_cols = []

    def fit_transform(self, df):
        """Identifies column types, handles missing values, encodes, and scales data."""
        # Separate features and target
        X = df.drop(columns=[self.target_column])
        y = df[self.target_column]
        
        # Identify data types automatically
        self.numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
        self.categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
        
        processed_parts = []
        
        # Process Numerical Data
        if self.numerical_cols:
            num_data = X[self.numerical_cols]
            num_imputed = self.num_imputer.fit_transform(num_data)
            if self.scaler:
                num_scaled = self.scaler.fit_transform(num_imputed)
            else:
                num_scaled = num_imputed
            df_num = pd.DataFrame(num_scaled, columns=self.numerical_cols, index=X.index)
            processed_parts.append(df_num)
            
        # Process Categorical Data
        if self.categorical_cols:
            cat_data = X[self.categorical_cols]
            cat_imputed = self.cat_imputer.fit_transform(cat_data)
            cat_encoded = self.encoder.fit_transform(cat_imputed)
            encoded_names = self.encoder.get_feature_names_out(self.categorical_cols)
            df_cat = pd.DataFrame(cat_encoded, columns=encoded_names, index=X.index)
            processed_parts.append(df_cat)
            
        # Combine processed columns back together
        X_processed = pd.concat(processed_parts, axis=1)
        
        return X_processed, y

    def transform(self, df):
        """Transforms new validation/test data using configurations learned during fit."""
        X = df.drop(columns=[self.target_column]) if self.target_column in df.columns else df
        
        processed_parts = []
        
        if self.numerical_cols:
            num_data = X[self.numerical_cols]
            num_imputed = self.num_imputer.transform(num_data)
            if self.scaler:
                num_scaled = self.scaler.transform(num_imputed)
            else:
                num_scaled = num_imputed
            df_num = pd.DataFrame(num_scaled, columns=self.numerical_cols, index=X.index)
            processed_parts.append(df_num)
            
        if self.categorical_cols:
            cat_data = X[self.categorical_cols]
            cat_imputed = self.cat_imputer.transform(cat_data)
            cat_encoded = self.encoder.transform(cat_imputed)
            encoded_names = self.encoder.get_feature_names_out(self.categorical_cols)
            df_cat = pd.DataFrame(cat_encoded, columns=encoded_names, index=X.index)
            processed_parts.append(df_cat)
            
        return pd.concat(processed_parts, axis=1)

from sklearn.datasets import make_classification
import pandas as pd
from model_selector import AutoModelSelector

if __name__ == "__main__":
    # 1. Generate a synthetic dataset with 500 rows
    X_syn, y_syn = make_classification(n_samples=500, n_features=5, random_state=42)
    
    # Pack it into a DataFrame to simulate a user upload
    df = pd.DataFrame(X_syn, columns=[f'Feature_{i}' for i in range(5)])
    df['Target'] = y_syn 
    
    # Introduce some fake missing data to test the preprocessor
    df.loc[10:20, 'Feature_0'] = None 

    print("Pipeline Initiated...\n")

    # 2. Run the Preprocessing Engine (From Phase 1)
    # Assuming AutoPreprocessor is imported or in the same file
    preprocessor = AutoPreprocessor(target_column='Target', scaling_method='standard')
    X_clean, y_clean = preprocessor.fit_transform(df)
    
    # 3. Run the Model Selection Engine (Phase 2)
    selector = AutoModelSelector(problem_type='classification')
    selector.fit(X_clean, y_clean)
    
    # 4. Extract the analytical intelligence
    summary = selector.get_model_summary()
    print("\nFinal Pipeline Summary:", summary)