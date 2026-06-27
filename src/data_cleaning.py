import pandas as pd
import numpy as np
import os

def clean_and_merge_data(demographics_path, survey_path, output_path):
    """
    Loads raw data, handles missing values, merges datasets, 
    calculates composite scores, and exports the processed dataframe.
    """
    # 1. Load data
    print(f"Loading demographics from {demographics_path}...")
    demo_df = pd.read_csv(demographics_path)
    print(f"Loading survey responses from {survey_path}...")
    survey_df = pd.read_csv(survey_path)
    
    # 2. Merge on employee_id (Inner Join)
    print("Merging datasets on 'employee_id'...")
    merged_df = pd.merge(demo_df, survey_df, on="employee_id", how="inner")
    
    # Verify row count
    original_demo_len = len(demo_df)
    original_survey_len = len(survey_df)
    merged_len = len(merged_df)
    print(f"Demographics count: {original_demo_len}, Survey count: {original_survey_len}, Merged count: {merged_len}")
    
    if merged_len < original_survey_len:
        print(f"Warning: Merged row count ({merged_len}) is less than survey count ({original_survey_len}). Some survey responses didn't match demographics.")
        
    # 3. Impute missing Likert scores with median
    likert_cols = ["q_work_life_balance", "q_manager_effectiveness", "q_career_growth"]
    for col in likert_cols:
        if col in merged_df.columns:
            median_val = merged_df[col].median()
            print(f"Imputing missing values in '{col}' with median: {median_val}")
            merged_df[col] = merged_df[col].fillna(median_val)
            
    # 4. Handle missing text comments
    if "open_comment" in merged_df.columns:
        print("Imputing missing open_comments with empty strings...")
        merged_df["open_comment"] = merged_df["open_comment"].fillna("")
        
    # Ensure there are no null values in target satisfaction_category column
    if "satisfaction_category" in merged_df.columns:
        null_count = merged_df["satisfaction_category"].isnull().sum()
        if null_count > 0:
            print(f"Dropping {null_count} rows with null satisfaction_category...")
            merged_df = merged_df.dropna(subset=["satisfaction_category"])
            
    # 5. Create Composite Score
    print("Calculating composite engagement score...")
    merged_df["composite_engagement_score"] = merged_df[likert_cols].mean(axis=1).round(2)
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Save the cleaned dataset
    merged_df.to_csv(output_path, index=False)
    print(f"Cleaned and merged data successfully exported to {output_path}")
    return merged_df

if __name__ == "__main__":
    # Standard workspace paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    demo_path = os.path.join(base_dir, "data", "raw", "demographics.csv")
    survey_path = os.path.join(base_dir, "data", "raw", "survey_responses.csv")
    output_path = os.path.join(base_dir, "data", "processed", "clean_survey_data.csv")
    clean_and_merge_data(demo_path, survey_path, output_path)
