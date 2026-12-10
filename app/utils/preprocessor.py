import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib
import os

def create_preprocessor():
    try:
        # Load the training data
        df = pd.read_csv('../data/Kepler.csv')
        
        # Keep only CANDIDATE and CONFIRMED
        df = df[df['koi_disposition'].isin(['CONFIRMED', 'CANDIDATE'])]
        
        # Drop the columns the model doesn't use
        columns_to_drop = ['kepid', 'kepoi_name', 'kepler_name', 'koi_pdisposition',
                          'koi_score', 'koi_teq_err1', 'koi_teq_err2', 'koi_tce_plnt_num',
                          'koi_disposition']  # the target column goes too
        df = df.drop(columns=columns_to_drop)
        
        # One-hot encode the categorical column
        if 'koi_tce_delivname' in df.columns:
            dummies = pd.get_dummies(df['koi_tce_delivname'], prefix='koi_tce_delivname')
            df = df.drop(columns=['koi_tce_delivname'])
            expected_dummies = ['koi_tce_delivname_q1_q16_tce', 
                              'koi_tce_delivname_q1_q17_dr24_tce']
            dummies = dummies[expected_dummies]
            df = pd.concat([df, dummies], axis=1)
        
        # Fill missing values with the median
        df = df.fillna(df.median(numeric_only=True))
        
        # Engineered features
        df['depth_duration_ratio'] = df['koi_depth'] / (df['koi_duration'] + 1e-6)
        df['insol_prad_ratio'] = df['koi_insol'] / (df['koi_prad'] + 1e-6)
        df['stellar_luminosity_proxy'] = df['koi_steff'] * (df['koi_srad'] ** 2)
        
        # Fit the scaler
        scaler = StandardScaler()
        scaler.fit(df)
        
        # Save the preprocessor
        preprocessor = {
            'scaler': scaler,
            'features': df.columns.tolist()
        }
        
        # Make sure the models folder exists
        os.makedirs('../models', exist_ok=True)
        
        # Save the preprocessor
        joblib.dump(preprocessor, '../models/preprocessor.pkl')
        print("Preprocessor created and saved.")
        print(f"Saved features: {df.columns.tolist()}")
        
    except Exception as e:
        print(f"Error creating the preprocessor: {str(e)}")

if __name__ == "__main__":
    create_preprocessor()