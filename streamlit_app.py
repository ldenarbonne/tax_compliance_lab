"""Entry point for Streamlit Community Cloud (default main file: streamlit_app.py)."""
import streamlit as st

nav = st.navigation({
    "Home": [
        st.Page("Overview.py", title="Overview", icon="🏛️", default=True),
    ],
    "Data": [
        st.Page("pages/1_Data_Pipeline_and_Governance.py", title="Data Pipeline & Governance", icon="🗄️"),
    ],
    "Analytics & Models": [
        st.Page("pages/2_Exploratory_Risk_Analytics.py", title="Exploratory Risk Analytics", icon="🔎"),
        st.Page("pages/3_Audit_Targeting_Model.py", title="Audit Targeting Model", icon="🎯"),
        st.Page("pages/4_Tax_Gap_Monitoring.py", title="Tax Gap Monitoring", icon="📉"),
    ],
    "Reporting & Cooperation": [
        st.Page("pages/5_Executive_Dashboard.py", title="Executive Dashboard", icon="📈"),
        st.Page("pages/6_International_Data_Exchange.py", title="International Data Exchange", icon="🌐"),
        st.Page("pages/7_Data_Gaps_and_Requests.py", title="Data Gaps & Requests", icon="🗂️"),
    ],
})
nav.run()
