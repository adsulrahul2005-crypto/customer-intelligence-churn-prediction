
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib

st.set_page_config(
    page_title="Customer Intelligence Platform",
    page_icon="📊",
    layout="wide"
)

# Load Data and Model
df = pd.read_csv("data/processed/cleaned_customer_data.csv")

model = joblib.load("models/churn_pipeline.pkl")

# Sidebar Navigation
st.sidebar.title("Customer Intelligence")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Customer Analysis",
        "Churn Prediction",
        "Risk Analysis",
        "Business Insights"
    ]
)


# PAGE 1: OVERVIEW
if page == "Overview":

    st.title("📊 Customer Intelligence Dashboard")

    total = len(df)
    churned = (df["Churn"] == "Yes").sum()
    rate = churned / total * 100
    avg_charges = df["MonthlyCharges"].mean()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Customers", total)
    c2.metric("Churned Customers", churned)
    c3.metric("Churn Rate", f"{rate:.2f}%")
    c4.metric("Avg Monthly Charges", f"${avg_charges:.2f}")

    churn_data = df["Churn"].value_counts().reset_index()
    churn_data.columns = ["Churn", "Customers"]

    fig = px.pie(
        churn_data,
        names="Churn",
        values="Customers",
        hole=0.4,
        title="Customer Churn Distribution"
    )

    st.plotly_chart(fig, use_container_width=True)


# PAGE 2: CUSTOMER ANALYSIS
elif page == "Customer Analysis":

    st.title("📈 Customer Analysis")

    contract_data = pd.crosstab(
        df["Contract"],
        df["Churn"]
    ).reset_index()

    fig = px.bar(
        contract_data,
        x="Contract",
        y=["No", "Yes"],
        barmode="group",
        title="Churn by Contract"
    )

    st.plotly_chart(fig, use_container_width=True)

    fig2 = px.histogram(
        df,
        x="tenure",
        color="Churn",
        title="Customer Tenure Analysis"
    )

    st.plotly_chart(fig2, use_container_width=True)

    fig3 = px.box(
        df,
        x="Churn",
        y="MonthlyCharges",
        color="Churn",
        title="Monthly Charges vs Churn"
    )

    st.plotly_chart(fig3, use_container_width=True)


# PAGE 3: CHURN PREDICTION
elif page == "Churn Prediction":

    st.title("🔮 Customer Churn Prediction")

    st.write("Enter complete customer information.")

    with st.form("customer_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            gender = st.selectbox(
                "Gender", ["Male", "Female"]
            )

            senior = st.selectbox(
                "Senior Citizen", [0, 1]
            )

            partner = st.selectbox(
                "Partner", ["Yes", "No"]
            )

            dependents = st.selectbox(
                "Dependents", ["Yes", "No"]
            )

            tenure = st.number_input(
                "Tenure (Months)", 0, 72, 12
            )

            phone = st.selectbox(
                "Phone Service", ["Yes", "No"]
            )

            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["Yes", "No", "No phone service"]
            )

            internet = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

            online_security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )

            online_backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )

        with col2:
            device_protection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )

            tech_support = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )

            streaming_tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )

            streaming_movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )

            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )

            paperless = st.selectbox(
                "Paperless Billing", ["Yes", "No"]
            )

            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

            monthly = st.number_input(
                "Monthly Charges", 0.0, 200.0, 70.0
            )

            total_charges = st.number_input(
                "Total Charges", 0.0, 10000.0, 840.0
            )

        submit = st.form_submit_button("Predict Churn")

    if submit:

        customer = {
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple_lines,
            "InternetService": internet,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total_charges
        }

        input_df = pd.DataFrame([customer])

        prediction = model.predict(input_df)[0]

        probability = model.predict_proba(input_df)[0][1]

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("⚠️ Customer is likely to Churn!")
        else:
            st.success("✅ Customer is likely to Stay!")

        st.metric(
            "Churn Probability",
            f"{probability * 100:.2f}%"
        )



# PAGE 4: RISK ANALYSIS
elif page == "Risk Analysis":

    st.title("⚠️ Customer Risk Analysis")

    # Load Risk Data
    risk_df = pd.read_csv(
        "data/processed/customer_risk_data.csv"
    )

    # Risk Counts
    low = (risk_df["Risk_Level"] == "Low Risk").sum()
    medium = (risk_df["Risk_Level"] == "Medium Risk").sum()
    high = (risk_df["Risk_Level"] == "High Risk").sum()

    risk_counts = pd.DataFrame({
        "Risk Level": ["Low Risk", "Medium Risk", "High Risk"],
        "Customers": [low, medium, high]
    })

    # Customer Metrics
    c1, c2, c3 = st.columns(3)

    c1.metric("🟢 Low Risk Customers", low)
    c2.metric("🟡 Medium Risk Customers", medium)
    c3.metric("🔴 High Risk Customers", high)

    st.divider()

    # Risk Distribution Chart
    st.subheader("📊 Customer Risk Distribution")

    fig = px.pie(
        risk_counts,
        names="Risk Level",
        values="Customers",
        hole=0.4,
        title="Low, Medium and High Risk Customers"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # Customer Risk Filter
    st.subheader("🔍 Customer Risk List")

    selected_risk = st.selectbox(
        "Select Risk Category",
        [
            "All Risk Levels",
            "High Risk",
            "Medium Risk",
            "Low Risk"
        ]
    )

    # Filter Data
    if selected_risk == "All Risk Levels":

        filtered_risk_df = risk_df.copy()

    else:

        filtered_risk_df = risk_df[
            risk_df["Risk_Level"] == selected_risk
        ].copy()

    # Sort by Probability
    filtered_risk_df = filtered_risk_df.sort_values(
        by="Churn_Probability",
        ascending=False
    )

    # Total Customers
    st.metric(
        "Total Customers in Selected Category",
        len(filtered_risk_df)
    )

    # Display Customer Table
    st.dataframe(
        filtered_risk_df[
            [
                "tenure",
                "MonthlyCharges",
                "Churn_Probability",
                "Risk_Level"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )

    # Risk Information
    st.divider()

    st.info(
        "Risk categories are based on demo probability thresholds: "
        "Low Risk (< 30%), Medium Risk (30% to 60%), "
        "High Risk (60% or above). These thresholds require "
        "business validation."
    )



# PAGE 5: BUSINESS INSIGHTS
elif page == "Business Insights":

    st.title("💼 Customer Business Insights")

    # Contract Churn Analysis
    st.subheader("1. Churn by Contract")

    contract_data = pd.crosstab(
        df["Contract"],
        df["Churn"],
        normalize="index"
    ).reset_index()

    contract_data["Yes"] = contract_data["Yes"] * 100
    contract_data["No"] = contract_data["No"] * 100

    fig1 = px.bar(
        contract_data,
        x="Contract",
        y=["No", "Yes"],
        barmode="group",
        title="Contract-wise Churn Percentage",
        labels={"value": "Percentage"}
    )

    st.plotly_chart(fig1, use_container_width=True)

    # Internet Service Analysis
    st.subheader("2. Churn by Internet Service")

    internet_data = pd.crosstab(
        df["InternetService"],
        df["Churn"],
        normalize="index"
    ).reset_index()

    internet_data["Yes"] *= 100
    internet_data["No"] *= 100

    fig2 = px.bar(
        internet_data,
        x="InternetService",
        y=["No", "Yes"],
        barmode="group",
        title="Internet Service-wise Churn"
    )

    st.plotly_chart(fig2, use_container_width=True)

    # Revenue at Risk
    st.subheader("3. Revenue at Risk")

    risk_df = pd.read_csv(
        "data/processed/customer_risk_data.csv"
    )

    high_risk = risk_df[
        risk_df["Risk_Level"] == "High Risk"
    ]

    revenue_at_risk = high_risk["MonthlyCharges"].sum()

    c1, c2 = st.columns(2)

    c1.metric(
        "High Risk Customers",
        len(high_risk)
    )

    c2.metric(
        "Monthly Revenue at Risk",
        f"${revenue_at_risk:,.2f}"
    )

    # Business Recommendations
    st.subheader("4. Business Recommendations")

    st.markdown("""
    - Offer retention discounts to high-risk customers.
    - Encourage long-term contract subscriptions.
    - Improve technical support for Fiber optic customers.
    - Contact customers with high monthly charges.
    - Improve customer service experience.
    """)

    st.info(
        "Revenue at Risk is an estimated exposure based on "
        "the project's demo risk categories."
    )
