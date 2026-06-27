import pandas as pd
import numpy as np
import scipy.stats as stats
import json
import os

def run_hypothesis_testing(data_path, output_json_path):
    """
    Performs a Kruskal-Wallis H-test to check if overall_satisfaction
    differs significantly across departments, and saves the results to JSON.
    """
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    
    # Check if necessary columns exist
    if 'overall_satisfaction' not in df.columns or 'department' not in df.columns:
        raise ValueError("Data must contain 'overall_satisfaction' and 'department' columns.")
        
    print("Grouping satisfaction scores by department...")
    departments = df['department'].unique()
    groups = [df[df['department'] == dept]['overall_satisfaction'].values for dept in departments]
    
    print(f"Running Kruskal-Wallis H-test across {len(departments)} departments: {list(departments)}")
    # Kruskal-Wallis H-test (non-parametric equivalent of ANOVA)
    statistic, p_value = stats.kruskal(*groups)
    
    print(f"Test Statistic: {statistic:.6f}")
    print(f"p-value: {p_value:.6e}")
    
    results = {
        "test_name": "Kruskal-Wallis H-test",
        "statistic": float(statistic),
        "p_value": float(p_value)
    }
    
    # Save to JSON
    print(f"Saving statistical results to {output_json_path}...")
    with open(output_json_path, 'w') as f:
        json.dump(results, f, indent=4)
        
    print("Hypothesis testing completed and saved.")
    return results

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data", "processed", "clean_survey_data.csv")
    output_json_path = os.path.join(base_dir, "statistical_results.json")
    run_hypothesis_testing(data_path, output_json_path)
