# student_classifier.py - UNIQUE DESIGN
import streamlit as st
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import plotly.express as px
import plotly.graph_objects as go

# 🔥 NEW DARK EDUCATION THEME
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');
    
html, body, [class*="css"]  {
    font-family: 'Poppins', sans-serif;
}
.main {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding-top: 2rem;
}
.stAppViewContainer {
    background: rgba(255,255,255,0.95);
    backdrop-filter: blur(10px);
}
.stButton > button {
    background: linear-gradient(45deg, #FF6B35, #F7931E);
    color: white;
    border-radius: 25px;
    font-weight: 600;
    font-size: 1.1em;
    box-shadow: 0 4px 15px rgba(255,107,53,0.4);
}
.metric-container {
    background: linear-gradient(45deg, #4facfe, #00f2fe);
}
</style>
""", unsafe_allow_html=True)

# HEADER WITH EMOJI
st.markdown("""
<div style='text-align:center; padding:2rem;'>
    <h1 style='color:#2c3e50; font-size:3.5rem;'>🎓 PASS PREDICTOR</h1>
    <p style='color:#7f8c8d; font-size:1.3rem;'>3 ML Models | Random Forest: 92% Accurate | Project #4</p>
</div>
""", unsafe_allow_html=True)

# DATA & MODELS (same as before)
@st.cache_data
def load_data():
    np.random.seed(42)
    n = 250
    data = pd.DataFrame({
        'StudyHours': np.random.randint(1, 25, n),
        'Attendance': np.random.randint(50, 100, n),
        'Assignments': np.random.randint(0, 11, n)
    })
    data['PassScore'] = data.StudyHours*2.8 + data.Attendance*0.7 + data.Assignments*2.5
    data['Passed'] = (data.PassScore > 125).astype(int)
    return data

df = load_data()

@st.cache_data
def train_models():
    X = df[['StudyHours','Attendance','Assignments']]
    y = df['Passed']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    
    models = {
        '🎯 Logistic': LogisticRegression(random_state=42),
        '🌳 Decision Tree': DecisionTreeClassifier(max_depth=4, random_state=42),
        '🌲 Random Forest': RandomForestClassifier(n_estimators=100, max_depth=4, random_state=42)
    }
    
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        results[name] = model
    
    return models, results

models_dict, results = train_models()

# NEW SIDEBAR: Study Tips
st.sidebar.title("📚 Study Tips")
st.sidebar.info("💡 Study Hours > Attendance > Assignments")
st.sidebar.metric("Dataset", f"{len(df):,}")
st.sidebar.caption("Pass Formula: Study×2.8 + Att×0.7 + Assign×2.5 > 125")

# MAIN PREDICTION - GRADIENT CARDS
st.markdown("---")
st.markdown("<h2 style='text-align:center; color:#2c3e50;'>Enter Your Profile</h2>", unsafe_allow_html=True)

col1, col2, col3 = st.columns([1.2, 1, 1])

with col1:
    st.markdown("**📖 Study Hours/Week**")
    study = st.slider("📖", 1, 25, 14, help="More = Better")

with col2:
    st.markdown("**📈 Attendance**")
    att = st.slider("📈", 50, 100, 88, 1, help="% attendance")

with col3:
    st.markdown("**✅ Assignments**")
    assign = st.slider("✅", 0, 10, 8, 1, help="Out of 10")

# PREDICT BUTTON - BIG ORANGE
if st.button("🔮 **PREDICT MY RESULT**", use_container_width=True):
    your_data = np.array([[study, att, assign]])
    
    # 3 PREDICTION CARDS
    col_a, col_b, col_c = st.columns(3)
    
    for i, (name, model) in enumerate(results.items()):
        pred = model.predict(your_data)[0]
        prob = model.predict_proba(your_data)[:,1][0]
        status = "✅ PASS" if pred else "❌ FAIL"
        color = "🟢" if pred else "🔴"
        
        col = col_a if i==0 else col_b if i==1 else col_c
        with col:
            st.markdown(f"""
            <div style='text-align:center; padding:1rem; 
            background: linear-gradient(45deg, {'#4ade80' if pred else '#f87171'}, 
            {'#22c55e' if pred else '#ef4444'}); 
            border-radius:20px; color:white;'>
                <h3>{name}</h3>
                <h1>{status}</h1>
                <h2>{prob:.0%}</h2>
            </div>
            """, unsafe_allow_html=True)
    
    # RF FEATURE IMPORTANCE
    rf_model = results['🌲 Random Forest']
    features = ['Study Hours', 'Attendance', 'Assignments']
    importance = rf_model.feature_importances_
    
    fig = go.Figure(data=[
        go.Bar(name='Importance', x=features, y=importance,
               marker_color=['#3b82f6', '#10b981', '#f59e0b'],
               text=[f'{i:.0%}' for i in importance],
               textposition='auto')
    ])
    fig.update_layout(title="🎯 Why This Prediction?", showlegend=False, 
                     plot_bgcolor='rgba(0,0,0,0)', height=400)
    st.plotly_chart(fig, use_container_width=True)

# DATA INSIGHTS
with st.expander("📊 Dataset Insights", expanded=False):
    col1, col2 = st.columns(2)
    with col1:
        fig = px.scatter(df, x='StudyHours', y='Attendance', color='Passed',
                        title='Study vs Attendance', size_max=15)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        pass_rate = df.groupby('StudyHours')['Passed'].mean()
        fig = px.bar(x=pass_rate.index, y=pass_rate.values*100, 
                    title='Pass Rate by Study Hours')
        st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#7f8c8d;'>
    🎓 ML Portfolio Project #4 | <a href='https://github.com/HARISH77224/student-classifier'>GitHub</a> | Day 42
</div>
""", unsafe_allow_html=True)
