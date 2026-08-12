import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="IT Support Intelligence",
    page_icon="🎫",
    layout="wide"
)


# =========================================================
# LOAD MODELS
# =========================================================

category_model = joblib.load(
    "models/best_category_model.pkl"
)

priority_model = joblib.load(
    "models/priority_model.pkl"
)


# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_csv(
    "data/tickets_1000.csv"
)

comparison_df = pd.read_csv(
    "models/model_comparison.csv"
)


# =========================================================
# TEAM MAPPING
# =========================================================

team_mapping = {

    "Network":
        "Network Support Team",

    "Hardware":
        "Hardware Support Team",

    "Software":
        "Software Support Team",

    "Account/Login":
        "IT Account Management Team",

    "Email":
        "Email Support Team",

    "Printer":
        "Hardware / Printer Support Team",

    "Security":
        "Cybersecurity Team",

    "Other":
        "General IT Support Team"
}


# =========================================================
# RESOLUTION SUGGESTIONS
# =========================================================

solutions = {

    "Network":
        "Check network connectivity, WiFi adapter status, "
        "router settings and reconnect to the network.",

    "Hardware":
        "Check physical connections, device power, "
        "drivers and hardware status.",

    "Software":
        "Restart the application, check for updates "
        "and reinstall the software if required.",

    "Account/Login":
        "Verify credentials, reset the password or "
        "contact the account administrator.",

    "Email":
        "Check internet connectivity, mailbox storage, "
        "email configuration and spam settings.",

    "Printer":
        "Check printer power, paper, connection, "
        "drivers and printer status.",

    "Security":
        "Disconnect suspicious devices or links, "
        "change credentials and contact the security "
        "team immediately.",

    "Other":
        "Perform basic troubleshooting and contact "
        "the general IT support team."
}


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("🎫 IT Support AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "🎯 Ticket Analyzer",
        "📊 Analytics Dashboard",
        "🤖 Model Comparison"
    ]
)


st.sidebar.divider()

st.sidebar.write(
    "**Technology Stack**"
)

st.sidebar.write("🐍 Python")
st.sidebar.write("🧠 Scikit-learn")
st.sidebar.write("📝 TF-IDF")
st.sidebar.write("🌐 Streamlit")
st.sidebar.write("📊 Pandas")


# =========================================================
# PAGE 1 — TICKET ANALYZER
# =========================================================

if page == "🎯 Ticket Analyzer":

    st.title(
        "🎫 IT Support Ticket Intelligence"
    )

    st.write(
        "AI-powered classification and prioritization "
        "of IT support tickets."
    )

    st.divider()

    ticket = st.text_area(
        "Describe the IT problem",
        height=150,
        placeholder=(
            "Example: My laptop cannot connect to WiFi "
            "and I have an important meeting in 30 minutes."
        )
    )

    if st.button(
        "🔍 Analyze Ticket",
        use_container_width=True
    ):

        if ticket.strip() == "":

            st.warning(
                "Please enter a support ticket."
            )

        else:

            # -----------------------------------------
            # CATEGORY
            # -----------------------------------------

            category = category_model.predict(
                [ticket]
            )[0]

            category_prob = (
                category_model.predict_proba(
                    [ticket]
                )[0]
            )

            category_confidence = (
                max(category_prob) * 100
            )


            # -----------------------------------------
            # PRIORITY
            # -----------------------------------------

            priority = priority_model.predict(
                [ticket]
            )[0]

            priority_prob = (
                priority_model.predict_proba(
                    [ticket]
                )[0]
            )

            priority_confidence = (
                max(priority_prob) * 100
            )


            # -----------------------------------------
            # TEAM
            # -----------------------------------------

            team = team_mapping.get(
                category,
                "General IT Support Team"
            )


            # -----------------------------------------
            # SOLUTION
            # -----------------------------------------

            solution = solutions.get(
                category,
                "Contact IT support for assistance."
            )


            # -----------------------------------------
            # RESULTS
            # -----------------------------------------

            st.divider()

            st.subheader(
                "🎯 Ticket Analysis"
            )

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Category",
                    category
                )

                st.caption(
                    f"Confidence: "
                    f"{category_confidence:.2f}%"
                )

            with col2:

                if priority == "High":

                    display_priority = "🔴 HIGH"

                elif priority == "Medium":

                    display_priority = "🟡 MEDIUM"

                else:

                    display_priority = "🟢 LOW"

                st.metric(
                    "Priority",
                    display_priority
                )

                st.caption(
                    f"Confidence: "
                    f"{priority_confidence:.2f}%"
                )

            with col3:

                st.metric(
                    "Assigned Team",
                    team
                )


            st.subheader(
                "💡 Suggested Resolution"
            )

            st.info(solution)


            st.subheader(
                "📋 Ticket Details"
            )

            result = pd.DataFrame({

                "Field": [
                    "Ticket",
                    "Category",
                    "Priority",
                    "Assigned Team"
                ],

                "Value": [
                    ticket,
                    category,
                    priority,
                    team
                ]
            })

            st.dataframe(
                result,
                use_container_width=True,
                hide_index=True
            )


# =========================================================
# PAGE 2 — ANALYTICS DASHBOARD
# =========================================================

elif page == "📊 Analytics Dashboard":

    st.title(
        "📊 IT Support Analytics Dashboard"
    )

    st.write(
        "Overview of the support ticket dataset."
    )

    st.divider()


    # -----------------------------------------
    # METRICS
    # -----------------------------------------

    total_tickets = len(df)

    high_priority = len(
        df[df["priority"] == "High"]
    )

    medium_priority = len(
        df[df["priority"] == "Medium"]
    )

    low_priority = len(
        df[df["priority"] == "Low"]
    )


    col1, col2, col3, col4 = st.columns(4)


    with col1:

        st.metric(
            "Total Tickets",
            total_tickets
        )


    with col2:

        st.metric(
            "🔴 High Priority",
            high_priority
        )


    with col3:

        st.metric(
            "🟡 Medium Priority",
            medium_priority
        )


    with col4:

        st.metric(
            "🟢 Low Priority",
            low_priority
        )


    st.divider()


    # -----------------------------------------
    # CATEGORY DISTRIBUTION
    # -----------------------------------------

    st.subheader(
        "📌 Tickets by Category"
    )

    category_counts = (
        df["category"]
        .value_counts()
    )


    fig1, ax1 = plt.subplots()

    category_counts.plot(
        kind="bar",
        ax=ax1
    )

    ax1.set_xlabel(
        "Category"
    )

    ax1.set_ylabel(
        "Number of Tickets"
    )

    ax1.set_title(
        "Ticket Category Distribution"
    )

    plt.xticks(
        rotation=45,
        ha="right"
    )

    plt.tight_layout()

    st.pyplot(fig1)


    # -----------------------------------------
    # PRIORITY DISTRIBUTION
    # -----------------------------------------

    st.subheader(
        "🚨 Priority Distribution"
    )

    priority_counts = (
        df["priority"]
        .value_counts()
    )


    fig2, ax2 = plt.subplots()

    priority_counts.plot(
        kind="bar",
        ax=ax2
    )

    ax2.set_xlabel(
        "Priority"
    )

    ax2.set_ylabel(
        "Number of Tickets"
    )

    ax2.set_title(
        "Ticket Priority Distribution"
    )

    plt.tight_layout()

    st.pyplot(fig2)


    # -----------------------------------------
    # CATEGORY VS PRIORITY
    # -----------------------------------------

    st.subheader(
        "📈 Category vs Priority"
    )

    cross_table = pd.crosstab(
        df["category"],
        df["priority"]
    )


    fig3, ax3 = plt.subplots()

    cross_table.plot(
        kind="bar",
        stacked=True,
        ax=ax3
    )

    ax3.set_xlabel(
        "Category"
    )

    ax3.set_ylabel(
        "Number of Tickets"
    )

    ax3.set_title(
        "Category vs Priority"
    )

    plt.xticks(
        rotation=45,
        ha="right"
    )

    plt.tight_layout()

    st.pyplot(fig3)


    # -----------------------------------------
    # DATA TABLE
    # -----------------------------------------

    st.subheader(
        "📋 Dataset Preview"
    )

    st.dataframe(
        df.head(100),
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# PAGE 3 — MODEL COMPARISON
# =========================================================

elif page == "🤖 Model Comparison":

    st.title(
        "🤖 Machine Learning Model Comparison"
    )

    st.write(
        "Comparison of different machine learning "
        "algorithms used for ticket classification."
    )

    st.divider()


    # -----------------------------------------
    # RESULTS TABLE
    # -----------------------------------------

    st.subheader(
        "📊 Performance Comparison"
    )

    st.dataframe(
        comparison_df.style.format({
            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1 Score": "{:.2%}"
        }),
        use_container_width=True,
        hide_index=True
    )


    # -----------------------------------------
    # F1 SCORE
    # -----------------------------------------

    st.subheader(
        "🏆 F1 Score Comparison"
    )


    fig4, ax4 = plt.subplots()

    sorted_df = comparison_df.sort_values(
        "F1 Score"
    )

    ax4.barh(
        sorted_df["Model"],
        sorted_df["F1 Score"]
    )

    ax4.set_xlabel(
        "F1 Score"
    )

    ax4.set_title(
        "Model Performance"
    )

    ax4.set_xlim(
        0,
        1
    )

    plt.tight_layout()

    st.pyplot(fig4)


    # -----------------------------------------
    # ACCURACY
    # -----------------------------------------

    st.subheader(
        "🎯 Accuracy Comparison"
    )


    fig5, ax5 = plt.subplots()

    ax5.bar(
        comparison_df["Model"],
        comparison_df["Accuracy"]
    )

    ax5.set_ylabel(
        "Accuracy"
    )

    ax5.set_title(
        "Model Accuracy"
    )

    ax5.set_ylim(
        0,
        1
    )

    plt.xticks(
        rotation=30,
        ha="right"
    )

    plt.tight_layout()

    st.pyplot(fig5)


    # -----------------------------------------
    # BEST MODEL
    # -----------------------------------------

    best_row = comparison_df.loc[
        comparison_df["F1 Score"].idxmax()
    ]


    st.success(
        f"🏆 Best Model: "
        f"**{best_row['Model']}**  \n"
        f"F1 Score: "
        f"**{best_row['F1 Score']:.2%}**"
    )