import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import json

# 1. Page Configuration
st.set_page_config(
    page_title="Employee Satisfaction Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        text-align: center;
        border-top: 5px solid #4e73df;
    }
    .metric-value {
        font-size: 32px;
        font-weight: bold;
        color: #333;
    }
    .metric-label {
        font-size: 14px;
        color: #777;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    h1, h2, h3 {
        font-family: 'Inter', sans-serif;
        color: #2c3e50;
    }
    </style>
""", unsafe_allow_html=True)

# 2. Data Loading with Cache
@st.cache_data
def load_data():
    file_path = os.path.join("data", "processed", "clean_survey_data.csv")
    if not os.path.exists(file_path):
        # Fallback if running from a different working dir
        file_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "data", "processed", "clean_survey_data.csv"))
    df = pd.read_csv(file_path)
    return df

try:
    df_raw = load_data()
except Exception as e:
    st.error(f"Error loading survey data: {e}")
    st.info("Please run the preprocessing pipeline first to generate 'clean_survey_data.csv'.")
    st.stop()

# 3. Sidebar Filters
st.sidebar.image("https://img.icons8.com/color/96/000000/survey.png", width=80)
st.sidebar.title("Dashboard Filters")
st.sidebar.markdown("Use the controls below to filter survey respondents.")

# Department Filter
departments = sorted(df_raw['department'].dropna().unique().tolist())
selected_depts = st.sidebar.multiselect(
    "Select Departments",
    options=departments,
    default=departments,
    help="Filter data by employee department"
)

# Role Filter
roles = sorted(df_raw['role'].dropna().unique().tolist())
selected_roles = st.sidebar.multiselect(
    "Select Roles",
    options=roles,
    default=roles,
    help="Filter data by employee hierarchy/role"
)

# Filter Data
df_filtered = df_raw[
    (df_raw['department'].isin(selected_depts)) &
    (df_raw['role'].isin(selected_roles))
]

# 4. Main Panel Header
st.title("📊 Employee Satisfaction & Engagement Insights")
st.markdown("An interactive analysis of quantitative and qualitative employee feedback, highlighting drivers of organizational health.")

# 5. Top-Level KPIs (Metrics)
st.markdown("---")
col1, col2, col3, col4 = st.columns(4)

if not df_filtered.empty:
    avg_sat = df_filtered['overall_satisfaction'].mean()
    total_resp = len(df_filtered)
    avg_sent = df_filtered['sentiment_score'].mean()
    avg_comp = df_filtered['composite_engagement_score'].mean()
    
    # Delta calculations compared to the overall average
    overall_avg_sat = df_raw['overall_satisfaction'].mean()
    overall_avg_sent = df_raw['sentiment_score'].mean()
    sat_delta = avg_sat - overall_avg_sat
    sent_delta = avg_sent - overall_avg_sent
else:
    avg_sat, total_resp, avg_sent, avg_comp = 0.0, 0, 0.0, 0.0
    sat_delta, sent_delta = 0.0, 0.0

with col1:
    st.metric(
        label="Total Respondents",
        value=f"{total_resp:,}",
        delta=None
    )

with col2:
    st.metric(
        label="Avg Overall Satisfaction",
        value=f"{avg_sat:.2f} / 5.0",
        delta=f"{sat_delta:+.2f} vs company average" if len(selected_depts) < len(departments) or len(selected_roles) < len(roles) else None
    )

with col3:
    st.metric(
        label="Avg Comment Sentiment",
        value=f"{avg_sent:+.3f}",
        delta=f"{sent_delta:+.3f} vs company average" if len(selected_depts) < len(departments) or len(selected_roles) < len(roles) else None,
        help="Compound sentiment score ranges from -1.0 (extremely negative) to +1.0 (extremely positive)."
    )

with col4:
    st.metric(
        label="Avg Engagement Index",
        value=f"{avg_comp:.2f} / 5.0",
        delta=None,
        help="Composite rating computed from Work-Life Balance, Manager Effectiveness, and Career Growth."
    )

st.markdown("---")

# 6. Visualizations Section
if df_filtered.empty:
    st.warning("No data matches the selected filters. Please select at least one department and role.")
else:
    row1_col1, row1_col2 = st.columns(2)
    
    with row1_col1:
        st.subheader("🏢 Overall Satisfaction by Department")
        # Visualizing department satisfaction average
        dept_sat = df_filtered.groupby('department')['overall_satisfaction'].mean().reset_index()
        dept_sat = dept_sat.sort_values(by='overall_satisfaction', ascending=False)
        
        fig1 = px.bar(
            dept_sat,
            x='department',
            y='overall_satisfaction',
            color='overall_satisfaction',
            color_continuous_scale=px.colors.sequential.Viridis,
            labels={'overall_satisfaction': 'Avg Satisfaction', 'department': 'Department'},
            text_auto='.2f'
        )
        fig1.update_layout(
            yaxis_range=[1, 5],
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            margin=dict(l=20, r=20, t=20, b=20),
            coloraxis_showscale=False
        )
        st.plotly_chart(fig1, use_container_width=True)
        
    with row1_col2:
        st.subheader("💬 Comment Sentiment vs. Overall Satisfaction")
        # Scatter plot of VADER sentiment compound score vs numerical satisfaction
        fig2 = px.scatter(
            df_filtered,
            x='sentiment_score',
            y='overall_satisfaction',
            color='satisfaction_category',
            color_discrete_map={'Low': '#e74c3c', 'Medium': '#f1c40f', 'High': '#2ecc71'},
            category_orders={'satisfaction_category': ['Low', 'Medium', 'High']},
            labels={'sentiment_score': 'Sentiment score (VADER)', 'overall_satisfaction': 'Overall Satisfaction', 'satisfaction_category': 'Category'},
            opacity=0.6,
            hover_data=['role', 'department', 'tenure_years']
        )
        # Add Jitter/jitter-like structure by adding slight noise to overall_satisfaction y-axis for better visibility
        fig2.update_traces(marker=dict(size=10, line=dict(width=1, color='DarkSlateGrey')))
        fig2.update_layout(
            yaxis_range=[0.5, 5.5],
            xaxis_range=[-1.1, 1.1],
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            margin=dict(l=20, r=20, t=20, b=20)
        )
        st.plotly_chart(fig2, use_container_width=True)
        
    st.markdown("---")
    
    # Row 2: Secondary Analysis
    row2_col1, row2_col2 = st.columns(2)
    
    with row2_col1:
        st.subheader("📈 Satisfaction & Sentiment Drivers (Feature Importances)")
        # Show top features from our serialized JSON if available
        feat_importance_path = "feature_importance.json"
        if os.path.exists(feat_importance_path):
            with open(feat_importance_path, 'r') as f:
                feat_importances = json.load(f)
            
            # Take top 10 features
            top_feats = pd.DataFrame(list(feat_importances.items())[:10], columns=['Feature', 'Importance'])
            # Rename for display
            top_feats['Feature'] = top_feats['Feature'].apply(lambda x: x.replace('q_', 'Rating: ').replace('tfidf_', 'Comment Word: \"').replace('_', ' '))
            top_feats['Feature'] = top_feats['Feature'].apply(lambda x: x + '\"' if 'Comment Word:' in x else x)
            top_feats = top_feats.sort_values(by='Importance', ascending=True)
            
            fig3 = px.bar(
                top_feats,
                x='Importance',
                y='Feature',
                orientation='h',
                color='Importance',
                color_continuous_scale=px.colors.sequential.Plasma,
                labels={'Importance': 'Relative Predictive Weight', 'Feature': 'Driver Feature'}
            )
            fig3.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                margin=dict(l=20, r=20, t=20, b=20),
                coloraxis_showscale=False
            )
            st.plotly_chart(fig3, use_container_width=True)
        else:
            st.info("Feature importance data is missing. Train the model to see feature importances.")
            
    with row2_col2:
        st.subheader("📋 Sample Open-Ended Comments")
        # Display open comments and their sentiment
        comments_df = df_filtered[df_filtered['open_comment'].notna() & (df_filtered['open_comment'] != "")][
            ['department', 'role', 'sentiment_score', 'overall_satisfaction', 'open_comment']
        ]
        if not comments_df.empty:
            # Sort by absolute sentiment score to show interesting comments
            comments_df['abs_sentiment'] = comments_df['sentiment_score'].abs()
            sample_comments = comments_df.sort_values(by='abs_sentiment', ascending=False).head(10).drop(columns=['abs_sentiment'])
            
            # Format display
            st.dataframe(
                sample_comments,
                column_config={
                    "department": "Dept",
                    "role": "Role",
                    "sentiment_score": st.column_config.NumberColumn("Sentiment", format="%.2f"),
                    "overall_satisfaction": st.column_config.NumberColumn("Rating", format="%d"),
                    "open_comment": "Employee Comment"
                },
                hide_index=True,
                use_container_width=True
            )
        else:
            st.write("No comment data available for this selection.")
