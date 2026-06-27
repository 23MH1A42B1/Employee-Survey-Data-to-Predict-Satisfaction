import pandas as pd
import numpy as np
import random
import os

def generate_survey_data(num_employees=1000):
    """
    Generates synthetic employee survey and demographic data.
    Returns two DataFrames: demographics and survey_responses.
    """
    np.random.seed(42)
    random.seed(42)
    
    # 1. Demographics
    emp_ids = [f"EMP{str(i).zfill(4)}" for i in range(1, num_employees + 1)]
    departments = ["Sales", "Engineering", "HR", "Marketing", "Finance"]
    roles = ["Individual Contributor", "Manager", "Director"]
    
    demographics = pd.DataFrame({
        "employee_id": emp_ids,
        "department": np.random.choice(departments, num_employees, p=[0.3, 0.4, 0.05, 0.15, 0.1]),
        "role": np.random.choice(roles, num_employees, p=[0.75, 0.20, 0.05]),
        "tenure_years": np.random.normal(4, 3, num_employees).clip(0.5, 20).round(1)
    })
    
    # 2. Survey Responses (1-5 Likert Scale)
    work_life = np.random.normal(3.5, 1.0, num_employees).clip(1, 5).round()
    manager_rating = np.random.normal(3.8, 1.0, num_employees).clip(1, 5).round()
    career_growth = np.random.normal(3.2, 1.2, num_employees).clip(1, 5).round()
    
    # Introduce artificial bias
    eng_mask = demographics['department'] == 'Engineering'
    work_life[eng_mask] = np.random.normal(2.5, 1.0, sum(eng_mask)).clip(1, 5).round()
    
    # Target Variable: Overall Satisfaction
    base_satisfaction = (work_life * 0.4) + (manager_rating * 0.4) + (career_growth * 0.2)
    overall_satisfaction = base_satisfaction + np.random.normal(0, 0.5, num_employees)
    overall_satisfaction = overall_satisfaction.clip(1, 5).round()
    
    # Categorical satisfaction for modeling
    satisfaction_category = pd.cut(overall_satisfaction, bins=[0, 2.5, 3.5, 5], labels=['Low', 'Medium', 'High'])
    
    # Open-ended comments
    comments = []
    for sat in satisfaction_category:
        if sat == 'High':
            comments.append(random.choice(["Great place to work!", "Love my team.", "Good benefits.", ""]))
        elif sat == 'Low':
            comments.append(random.choice(["Overworked and underpaid.", "Terrible management.", "No work life balance.", ""]))
        else:
            comments.append(random.choice(["It's okay.", "Could be better.", "Average experience.", ""]))
            
    survey_responses = pd.DataFrame({
        "employee_id": emp_ids,
        "q_work_life_balance": work_life,
        "q_manager_effectiveness": manager_rating,
        "q_career_growth": career_growth,
        "overall_satisfaction": overall_satisfaction,
        "satisfaction_category": satisfaction_category,
        "open_comment": comments
    })
    
    # Introduce some missing values randomly
    for col in ["q_work_life_balance", "q_manager_effectiveness"]:
        mask = np.random.rand(num_employees) < 0.05  # 5% missing
        survey_responses.loc[mask, col] = np.nan
        
    return demographics, survey_responses

if __name__ == "__main__":
    os.makedirs("data/raw", exist_ok=True)
    demo_df, survey_df = generate_survey_data()
    demo_df.to_csv("data/raw/demographics.csv", index=False)
    survey_df.to_csv("data/raw/survey_responses.csv", index=False)
    print("Mock data generated successfully.")
