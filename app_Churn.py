import os
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📊", layout="wide")

st.markdown("""
<style>
.hero{padding:26px;border-radius:16px;text-align:center;color:#fff;
 background:linear-gradient(135deg,#1565C0,#6a3fd6);margin-bottom:10px}
.hero h1{margin:0;font-size:38px}.hero p{margin:6px 0 0;opacity:.9;font-size:17px}
.stButton>button{border-radius:10px;font-weight:600}
</style>""", unsafe_allow_html=True)

FILES = ["customer_churn_model", "tfidf_vectorizer", "feature_names", "text_feature_names", "metadata"]


@st.cache_resource(show_spinner=False)
def load():
    if not all(os.path.exists(f"models/{f}.pkl") for f in FILES):
        from train_model import train
        with st.spinner("First run: training the model from customer_churn_nlp.csv ..."):
            train()
    return {f: joblib.load(f"models/{f}.pkl") for f in FILES}


try:
    A = load()
except FileNotFoundError:
    st.error("Put **customer_churn_nlp.csv** in the same folder as app.py and refresh.")
    st.stop()

model, tfidf = A["customer_churn_model"], A["tfidf_vectorizer"]
feature_names, text_names, meta = A["feature_names"], A["text_feature_names"], A["metadata"]

PRESETS = {
    "😡 Unhappy": (2, 95.5, 5, "Month-to-month", "Terrible internet speed, disconnects constantly! Overpriced charges."),
    "😊 Loyal": (36, 45.0, 0, "Two year", "Love the service, smooth connection and very helpful customer care!"),
    "😐 In-between": (10, 80.0, 3, "Month-to-month", "Network keeps dropping and the plan is too expensive."),
}
DEFAULTS = dict(tenure=12, charges=75.0, tickets=1, contract="Month-to-month", feedback="")
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("history", [])


def set_preset(name):
    t, c, s, k, f = PRESETS[name]
    st.session_state.update(tenure=t, charges=c, tickets=s, contract=k, feedback=f)


def build_row(tenure, charges, tickets, contract, text):
    d = {f: 0.0 for f in feature_names}
    d.update(Tenure=tenure, MonthlyCharges=charges, SupportTickets=tickets)
    if contract != "Month-to-month" and f"Contract_{contract}" in d:
        d[f"Contract_{contract}"] = 1
    vec = tfidf.transform([text]).toarray()[0]
    d.update(dict(zip(text_names, vec)))
    return pd.DataFrame([d])[feature_names], dict(zip(text_names, vec))


def factor_impacts(row, p):
    """What-if analysis: how much would the risk change if this factor were 'typical'?"""
    med = meta["medians"]
    groups = {"Tenure": ["Tenure"], "Monthly charges": ["MonthlyCharges"],
              "Support tickets": ["SupportTickets"],
              "Contract": [c for c in feature_names if c.startswith("Contract_")],
              "Feedback text": text_names}
    out = {}
    for g, cols in groups.items():
        r = row.copy()
        for c in cols:
            r[c] = med.get(c, 0)
        out[g] = p - model.predict_proba(r)[0][1]
    return out


def gauge(p):
    c = "#2fa36b" if p < .3 else "#f5a524" if p < .5 else "#e5484d"
    f = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number={"suffix": "%"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": c},
               "steps": [{"range": [0, 30], "color": "rgba(47,163,107,.2)"},
                         {"range": [30, 50], "color": "rgba(245,165,36,.2)"},
                         {"range": [50, 100], "color": "rgba(229,72,77,.2)"}]}))
    f.update_layout(height=250, margin=dict(l=20, r=20, t=20, b=0))
    return f


# ---------------- Sidebar ----------------
st.sidebar.title("📋 Project Details")
st.sidebar.success("Random Forest + TF-IDF (NLP)")
st.sidebar.markdown("**Developed by:** Mehakpreet Kaur")
st.sidebar.markdown("**Dataset:** 500 customers, 6 features")
m = meta["metrics"]
st.sidebar.metric("Test accuracy", f"{m['Accuracy']*100:.1f}%")
st.sidebar.metric("ROC-AUC", f"{m['ROC-AUC']:.3f}")
st.sidebar.caption("Scores are very high because the dataset is synthetic. See the About tab.")

st.markdown("<div class='hero'><h1>📊 Customer Churn Prediction</h1>"
            "<p>Machine Learning + Natural Language Processing to find customers who may leave</p></div>",
            unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["🔮 Predict", "📈 Model Insights", "📊 Data Explorer", "ℹ️ About"])

# ---------------- Tab 1: Predict ----------------
with tab1:
    st.caption("Quick examples:")
    for col, name in zip(st.columns(3), PRESETS):
        col.button(name, on_click=set_preset, args=(name,), width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("👤 Customer Information")
        tenure = st.number_input("Tenure (months)", 0, 120, key="tenure")
        charges = st.number_input("Monthly charges ($)", 0.0, 500.0, key="charges")
        tickets = st.number_input("Support tickets", 0, 50, key="tickets")
    with right:
        st.subheader("📝 Contract & Feedback")
        contract = st.selectbox("Contract type", ["Month-to-month", "One year", "Two year"], key="contract")
        feedback = st.text_area("Customer feedback", height=130, key="feedback",
                                placeholder="e.g. Internet disconnects frequently and support is slow.")

    if st.button("🚀 Predict Customer Churn", type="primary", width="stretch"):
        if not feedback.strip():
            st.warning("No feedback entered, so only the numeric details and contract are used.")
        row, tf = build_row(tenure, charges, tickets, contract, feedback)
        p = float(model.predict_proba(row)[0][1])
        churn = p >= 0.5
        level = "Low" if p < .3 else "Medium" if p < .5 else "High"

        st.markdown("---")
        g, r = st.columns([1, 1])
        g.plotly_chart(gauge(p), width="stretch")
        with r:
            st.metric("Churn probability", f"{p*100:.1f}%")
            st.metric("Risk level", {"Low": "✅ Low", "Medium": "🟠 Medium", "High": "⚠️ High"}[level])
            st.metric("Prediction", "Will likely LEAVE" if churn else "Will likely STAY")

        imp = factor_impacts(row, p)
        st.subheader("🔍 Why this prediction?")
        df_imp = pd.DataFrame({"Factor": list(imp), "Impact": [v * 100 for v in imp.values()]}).sort_values("Impact")
        fig = px.bar(df_imp, x="Impact", y="Factor", orientation="h",
                     color=df_imp["Impact"] > 0,
                     color_discrete_map={True: "#e5484d", False: "#2fa36b"},
                     labels={"Impact": "Change in churn risk (percentage points)"})
        fig.update_layout(showlegend=False, height=300, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")
        st.caption("Red = pushes risk up, green = pushes risk down (compared with a typical customer).")

        words = [k.replace("tfidf_", "") for k, v in tf.items() if v > 0]
        st.write("**Words recognised in feedback:** " + (", ".join(f"`{w}`" for w in words) if words else "none"))

        st.subheader("💡 Recommended actions")
        tips = []
        if contract == "Month-to-month":
            tips.append("Offer a discount for moving to a 1-year or 2-year contract.")
        if tickets >= 3:
            tips.append("Assign priority support and schedule a follow-up call.")
        if charges > meta["medians"]["MonthlyCharges"] * 1.2:
            tips.append("Review the plan price or offer a cheaper bundle.")
        if imp["Feedback text"] > 0.05:
            tips.append("Feedback is negative: contact the customer about the issues mentioned.")
        if churn:
            st.error("Customer is likely to churn.")
        else:
            st.success("Customer is likely to stay.")
            tips = tips or ["Send a thank-you message and a referral bonus."]
        for t in tips or ["Offer loyalty rewards and monitor the account."]:
            st.write("✅ " + t)

        st.session_state.history.append({
            "Tenure": tenure, "Charges": charges, "Tickets": tickets, "Contract": contract,
            "Feedback": feedback[:60], "Churn %": round(p * 100, 1), "Risk": level})

    if st.session_state.history:
        st.markdown("---")
        st.subheader("🕘 Prediction history (this session)")
        h = pd.DataFrame(st.session_state.history)
        st.dataframe(h, width="stretch")
        c1, c2 = st.columns(2)
        c1.download_button("📥 Download report (CSV)", h.to_csv(index=False), "churn_report.csv", "text/csv")
        if c2.button("Clear history"):
            st.session_state.history = []
            st.rerun()

# ---------------- Tab 2: Insights ----------------
with tab2:
    st.subheader("Model performance (held-out test set)")
    cols = st.columns(5)
    for c, (k, v) in zip(cols, m.items()):
        c.metric(k, f"{v:.3f}")
    a, b = st.columns(2)
    with a:
        cm = meta["confusion"]
        f = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                      x=["Stay", "Leave"], y=["Stay", "Leave"],
                      labels=dict(x="Predicted", y="Actual"), title="Confusion matrix")
        f.update_layout(height=340, coloraxis_showscale=False)
        st.plotly_chart(f, width="stretch")
    with b:
        imp = pd.Series(meta["importance"]).sort_values()
        f = px.bar(x=imp.values, y=[i.replace("tfidf_", "word: ") for i in imp.index],
                   orientation="h", title="Top features driving predictions",
                   labels={"x": "Importance", "y": ""})
        f.update_layout(height=340)
        st.plotly_chart(f, width="stretch")
    st.info(f"Trained on {meta['n_train']} customers, tested on {meta['n_test']}. "
            "Near-perfect scores come from the clean synthetic dataset, not from a flawless model.")

# ---------------- Tab 3: Data ----------------
with tab3:
    if not os.path.exists("customer_churn_nlp.csv"):
        st.info("Place customer_churn_nlp.csv next to app.py to see the data explorer.")
    else:
        df = pd.read_csv("customer_churn_nlp.csv")
        df["Status"] = df["Churn"].map({0: "Retained", 1: "Churned"})
        k = st.columns(4)
        k[0].metric("Customers", len(df))
        k[1].metric("Churn rate", f"{df.Churn.mean()*100:.1f}%")
        k[2].metric("Avg tenure", f"{df.Tenure.mean():.1f} mo")
        k[3].metric("Avg bill", f"${df.MonthlyCharges.mean():.0f}")
        a, b = st.columns(2)
        cr = df.groupby("Contract")["Churn"].mean().mul(100).reset_index()
        a.plotly_chart(px.bar(cr, x="Contract", y="Churn", title="Churn rate (%) by contract",
                              color="Contract"), width="stretch")
        b.plotly_chart(px.histogram(df, x="Tenure", color="Status", barmode="overlay", opacity=.7,
                                    title="Tenure by status"), width="stretch")
        c, d = st.columns(2)
        c.plotly_chart(px.box(df, x="Status", y="MonthlyCharges", color="Status",
                              title="Monthly charges"), width="stretch")
        d.plotly_chart(px.box(df, x="Status", y="SupportTickets", color="Status",
                              title="Support tickets"), width="stretch")
        with st.expander("View raw data"):
            st.dataframe(df.drop(columns="Status"), width="stretch")

# ---------------- Tab 4: About ----------------
with tab4:
    st.subheader("How the project works")
    st.markdown("""
1. **Data:** 500 customers with tenure, bill, support tickets, contract and written feedback.
2. **Split:** 80% training / 20% testing, done *before* text processing to avoid data leakage.
3. **NLP:** TF-IDF converts each feedback sentence into word-importance scores.
4. **Features:** numeric values + one-hot contract + TF-IDF scores are combined.
5. **Model:** a Random Forest (200 trees) learns the difference between customers who stay and leave.
6. **Prediction:** a new customer goes through the same steps and gets a churn probability.
7. **Explanation:** a what-if test shows which factor raised or lowered the risk.
""")
    st.subheader("Tech stack")
    st.write("Python, Pandas, Scikit-learn (Random Forest, TF-IDF), Plotly, Streamlit, Joblib")
    st.subheader("Limitations")
    st.warning("The dataset is synthetic and perfectly separable, so real-world accuracy would be lower. "
               "Feedback words not seen in training have no effect. Next step: test on the real Telco Churn dataset.")
st.markdown("<div style='text-align:center;color:gray;padding:20px'>Customer Churn Prediction System · "
            "Streamlit · Scikit-learn · TF-IDF</div>", unsafe_allow_html=True)
