import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# ============================================================
# Streamlit page configuration
# ============================================================

st.set_page_config(
    page_title="Federated Fraud Detection Dashboard",
    layout="wide",
)

st.title("Privacy-Preserving Federated Fraud Detection Dashboard")

st.markdown(
    """
    This dashboard demonstrates a federated learning prototype
    for financial fraud detection.

    The system simulates multiple financial institutions, where
    Bank A, Bank B, and Bank C train models locally without
    directly sharing their raw transaction data.
    """
)


# ============================================================
# Helper functions
# ============================================================

@st.cache_data
def load_csv(path):
    """
    Load a CSV file if it exists.
    """
    if os.path.exists(path):
        return pd.read_csv(path)

    return None


@st.cache_resource
def load_model(path):
    """
    Load a saved machine-learning model if it exists.
    """
    if os.path.exists(path):
        return joblib.load(path)

    return None


def show_metric_cards(df):
    """
    Display transaction and class-distribution information.
    """
    total_transactions = len(df)
    fraud_count = int(df["Class"].sum())
    legitimate_count = total_transactions - fraud_count

    fraud_rate = (
        fraud_count / total_transactions
    ) * 100 if total_transactions > 0 else 0

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Transactions", f"{total_transactions:,}")
    col2.metric("Fraud Transactions", f"{fraud_count:,}")
    col3.metric("Legitimate Transactions", f"{legitimate_count:,}")
    col4.metric("Fraud Rate", f"{fraud_rate:.4f}%")


def plot_bar_chart(df, metric_name):
    """
    Plot a model-comparison bar chart.
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(
        df["Model"],
        df[metric_name],
    )

    ax.set_title(f"{metric_name} Comparison")
    ax.set_xlabel("Model")
    ax.set_ylabel(metric_name)
    ax.tick_params(axis="x", rotation=30)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def plot_line_chart(df, x_col, y_col, title):
    """
    Plot performance across federated rounds.
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        df[x_col],
        df[y_col],
        marker="o",
    )

    ax.set_title(title)
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def assign_risk_level(probability):
    """
    Assign a simple risk category from fraud probability.
    """
    if probability >= 0.70:
        return "High Risk"

    if probability >= 0.30:
        return "Medium Risk"

    return "Low Risk"


def preprocess_for_federated_model(df):
    """
    Apply the same preprocessing used to train the current federated
    model (src/preprocessing/preprocessing.py): Time/Amount engineering
    followed by the shared StandardScaler. Must match training exactly,
    or predict_proba silently returns garbage (wrong feature scale,
    no error raised).
    """
    processed_df = df.copy()

    processed_df["Time"] = processed_df["Time"] / 172800.0

    processed_df["Amount"] = np.log1p(
        processed_df["Amount"].clip(lower=0)
    )

    feature_columns = [
        "Time",
        "V1", "V2", "V3", "V4", "V5", "V6", "V7",
        "V8", "V9", "V10", "V11", "V12", "V13", "V14",
        "V15", "V16", "V17", "V18", "V19", "V20", "V21",
        "V22", "V23", "V24", "V25", "V26", "V27", "V28",
        "Amount",
    ]

    scaler = joblib.load("models/shared_scaler.pkl")

    return scaler.transform(processed_df[feature_columns])


def calculate_prediction_metrics(
    y_true,
    y_pred,
    y_probability,
):
    """
    Calculate fraud-detection evaluation metrics.
    """
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    false_positive_rate = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else 0
    )

    false_negative_rate = (
        fn / (fn + tp)
        if (fn + tp) > 0
        else 0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0
    )

    if len(np.unique(y_true)) == 2:
        roc_auc = roc_auc_score(
            y_true,
            y_probability,
        )

        pr_auc = average_precision_score(
            y_true,
            y_probability,
        )

    else:
        roc_auc = np.nan
        pr_auc = np.nan

    return {
        "Accuracy": accuracy_score(
            y_true,
            y_pred,
        ),
        "Precision": precision_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "Recall": recall_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "F1-score": f1_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "ROC-AUC": roc_auc,
        "PR-AUC": pr_auc,
        "Specificity": specificity,
        "False Positive Rate": false_positive_rate,
        "False Negative Rate": false_negative_rate,
        "True Negative": int(tn),
        "False Positive": int(fp),
        "False Negative": int(fn),
        "True Positive": int(tp),
    }


# ============================================================
# Sidebar navigation
# ============================================================

page = st.sidebar.radio(
    "Navigation",
    [
        "Project Overview",
        "Dataset Summary",
        "Simulated Institutions",
        "Model Comparison",
        "Federated Learning Rounds",
        "CSV Upload Demo",
        "Anomaly Detection Analysis",
    ],
)


# ============================================================
# Load datasets, models, and result files
# ============================================================

cleaned_data = load_csv("data/legacy/cleaned_creditcard.csv")

bank_a = load_csv("data/legacy/bank_a.csv")
bank_b = load_csv("data/legacy/bank_b.csv")
bank_c = load_csv("data/legacy/bank_c.csv")

centralized_model = load_model(
    "models/centralized_random_forest.pkl"
)

federated_model = load_model(
    "models/federated_global_sgd.pkl"
)

isolation_forest_model = load_model(
    "models/isolation_forest.pkl"
)

local_results = load_csv(
    "results/local_model_results.csv"
)

centralized_results = load_csv(
    "results/centralized_results.csv"
)

federated_results = load_csv(
    "results/federated_results.csv"
)

final_comparison = load_csv(
    "results/final_model_comparison.csv"
)

isolation_forest_results = load_csv(
    "results/isolation_forest_results.csv"
)

isolation_forest_predictions = load_csv(
    "results/isolation_forest_predictions.csv"
)


# ============================================================
# Page 1: Project Overview
# ============================================================

if page == "Project Overview":
    st.header("Project Overview")

    st.write(
        """
        This project focuses on financial fraud detection using
        federated learning.

        Instead of combining raw transaction data in one central
        location, each simulated institution trains a model
        locally. The Flower federated learning server then
        aggregates model updates to produce a shared global model.
        """
    )

    st.subheader("Main Project Idea")

    st.markdown(
        """
        - Bank A, Bank B, and Bank C each hold their own
          transaction data.
        - Each bank trains a local fraud detection model.
        - Raw transaction data is not directly shared with the
          federated server.
        - Model parameters are exchanged during federated learning.
        - The aggregated global model is evaluated using fraud
          detection metrics.
        - An additional Isolation Forest module is included for
          financial anomaly detection analysis.
        """
    )

    st.subheader("Models Compared")

    st.markdown(
        """
        - Local models
        - Centralized Random Forest baseline
        - Federated SGD Logistic Regression
        - Isolation Forest anomaly detection model
        """
    )

    st.warning(
        """
        Federated learning reduces the need to transfer raw
        transaction data. However, this prototype does not
        implement differential privacy or secure aggregation and
        therefore does not guarantee complete privacy protection.
        """
    )


# ============================================================
# Page 2: Dataset Summary
# ============================================================

elif page == "Dataset Summary":
    st.header("Dataset Summary")

    if cleaned_data is None:
        st.error("data/cleaned_creditcard.csv was not found.")

    else:
        show_metric_cards(cleaned_data)

        st.subheader("Dataset Preview")

        st.dataframe(
            cleaned_data.head(10),
            use_container_width=True,
        )

        st.subheader("Class Distribution")

        class_dist = (
            cleaned_data["Class"]
            .value_counts()
            .reset_index()
        )

        class_dist.columns = [
            "Class",
            "Count",
        ]

        class_dist["Label"] = (
            class_dist["Class"].map(
                {
                    0: "Legitimate",
                    1: "Fraud",
                }
            )
        )

        st.dataframe(
            class_dist[
                [
                    "Label",
                    "Count",
                ]
            ],
            use_container_width=True,
        )


# ============================================================
# Page 3: Simulated Institutions
# ============================================================

elif page == "Simulated Institutions":
    st.header("Simulated Financial Institutions")

    if bank_a is None or bank_b is None or bank_c is None:
        st.error("One or more bank datasets are missing.")

    else:
        bank_summary = []

        for bank_name, bank_df in [
            ("Bank A", bank_a),
            ("Bank B", bank_b),
            ("Bank C", bank_c),
        ]:
            total = len(bank_df)
            fraud = int(bank_df["Class"].sum())
            legitimate = total - fraud

            fraud_rate = (
                fraud / total
            ) * 100 if total > 0 else 0

            bank_summary.append(
                {
                    "Institution": bank_name,
                    "Total Transactions": total,
                    "Fraud Transactions": fraud,
                    "Legitimate Transactions": legitimate,
                    "Fraud Rate (%)": round(
                        fraud_rate,
                        4,
                    ),
                    "Raw Data Shared": "No",
                }
            )

        bank_summary_df = pd.DataFrame(bank_summary)

        st.dataframe(
            bank_summary_df,
            use_container_width=True,
        )

        st.info(
            """
            Each bank dataset is stored separately to simulate
            institutional data ownership. During federated
            learning, the raw transaction files remain with their
            respective simulated clients.
            """
        )


# ============================================================
# Page 4: Model Comparison
# ============================================================

elif page == "Model Comparison":
    st.header("Model Performance Comparison")

    if final_comparison is None:
        st.error(
            """
            results/final_model_comparison.csv was not found.
            Run src/final_comparison.py first.
            """
        )

    else:
        st.subheader("Final Model Comparison Table")

        st.dataframe(
            final_comparison,
            use_container_width=True,
        )

        st.subheader("Performance Charts")

        chart_metric = st.selectbox(
            "Select metric to visualise",
            [
                "Accuracy",
                "Precision",
                "Recall",
                "F1-score",
                "ROC-AUC",
                "False Positive Rate",
            ],
        )

        if chart_metric in final_comparison.columns:
            plot_bar_chart(
                final_comparison,
                chart_metric,
            )

        else:
            st.warning(
                f"{chart_metric} is not available in the comparison file."
            )

        st.subheader("Key Interpretation")

        st.markdown(
            """
            - Local models show how each institution performs
              using only its own data.
            - The centralized model represents training using
              combined data.
            - The federated model demonstrates collaborative
              training without directly transferring raw
              transaction records to the central server.
            - The Random Forest and federated SGD models use
              different algorithms, so their performance should
              be interpreted as a practical comparison rather
              than a fully controlled same-algorithm comparison.
            """
        )


# ============================================================
# Page 5: Federated Learning Rounds
# ============================================================

elif page == "Federated Learning Rounds":
    st.header("Federated Learning Round Progress")

    if federated_results is None:
        st.error("results/federated_results.csv was not found.")

    else:
        st.subheader("Federated Learning Results by Round")

        st.dataframe(
            federated_results,
            use_container_width=True,
        )

        metric = st.selectbox(
            "Select metric to view across rounds",
            [
                "Accuracy",
                "Precision",
                "Recall",
                "F1-score",
                "ROC-AUC",
                "False Positive Rate",
            ],
        )

        if metric in federated_results.columns:
            plot_line_chart(
                federated_results,
                "Round",
                metric,
                f"Federated Learning {metric} Progress",
            )

        else:
            st.warning(
                f"{metric} is not available in the federated results file."
            )

        st.info(
            """
            This page displays the performance of the global
            federated model after each aggregation round. The CSV
            Upload Demo can use the final saved global model for
            transaction prediction.
            """
        )


# ============================================================
# Page 6: CSV Upload Demo
# ============================================================

elif page == "CSV Upload Demo":
    st.header("CSV Upload and Fraud Prediction Demo")

    st.write(
        """
        Upload transaction data and select either the centralized
        Random Forest or the final federated global model to
        generate fraud predictions.
        """
    )

    required_columns = [
        "Time",
        "V1",
        "V2",
        "V3",
        "V4",
        "V5",
        "V6",
        "V7",
        "V8",
        "V9",
        "V10",
        "V11",
        "V12",
        "V13",
        "V14",
        "V15",
        "V16",
        "V17",
        "V18",
        "V19",
        "V20",
        "V21",
        "V22",
        "V23",
        "V24",
        "V25",
        "V26",
        "V27",
        "V28",
        "Amount",
    ]

    prediction_model_name = st.radio(
        "Prediction Model",
        [
            "Centralized Random Forest",
            "Federated Global SGD Logistic Regression",
        ],
        horizontal=True,
    )

    if prediction_model_name == "Centralized Random Forest":
        selected_model = centralized_model
        default_threshold = 0.20
        selected_model_path = "models/centralized_random_forest.pkl"

        st.info(
            """
            The centralized Random Forest was trained using
            transaction data combined in one central location.
            """
        )

    else:
        selected_model = federated_model
        default_threshold = 0.50
        selected_model_path = "models/federated_global_sgd.pkl"

        st.info(
            """
            The federated global model was produced by
            aggregating locally trained model updates from Bank A,
            Bank B, and Bank C. Raw transaction records were not
            directly transmitted to the federated server.
            """
        )

    if selected_model is None:
        st.error(
            "The selected model was not found: "
            f"{selected_model_path}"
        )

        if prediction_model_name == "Federated Global SGD Logistic Regression":
            st.caption(
                """
                Run the Flower federated server and clients again
                after adding the final model-saving code to
                flwr_server.py.
                """
            )

    uploaded_file = st.file_uploader(
        "Upload transaction CSV",
        type=["csv"],
    )

    if uploaded_file is not None:
        try:
            uploaded_df = pd.read_csv(uploaded_file)

        except Exception as error:
            st.error(f"Unable to read the uploaded CSV: {error}")
            st.stop()

        st.subheader("Uploaded File Preview")

        st.dataframe(
            uploaded_df.head(10),
            use_container_width=True,
        )

        missing_columns = [
            column
            for column in required_columns
            if column not in uploaded_df.columns
        ]

        if missing_columns:
            st.error(
                "Invalid CSV. Missing columns: "
                f"{missing_columns}"
            )

        elif selected_model is None:
            st.warning(
                """
                The CSV structure is valid, but prediction cannot
                run because the selected model file is missing.
                """
            )

        else:
            st.success(
                "CSV accepted. Prediction model: "
                f"{prediction_model_name}"
            )

            X_uploaded = uploaded_df[
                required_columns
            ].copy()

            if prediction_model_name == "Federated Global SGD Logistic Regression":
                X_prediction = preprocess_for_federated_model(
                    X_uploaded
                )
            else:
                X_prediction = X_uploaded

            try:
                fraud_probability = (
                    selected_model.predict_proba(
                        X_prediction
                    )[:, 1]
                )

            except Exception as error:
                st.error(
                    """
                    Prediction failed. Confirm that the saved
                    model and dashboard preprocessing are
                    consistent.
                    """
                )
                st.exception(error)
                st.stop()

            threshold = st.slider(
                "Fraud Prediction Threshold",
                min_value=0.01,
                max_value=0.99,
                value=default_threshold,
                step=0.01,
            )

            prediction = (
                fraud_probability >= threshold
            ).astype(int)

            result_df = uploaded_df.copy()

            result_df["Prediction Model"] = prediction_model_name
            result_df["Fraud Probability"] = fraud_probability
            result_df["Prediction"] = prediction

            result_df["Prediction Label"] = (
                result_df["Prediction"].map(
                    {
                        0: "Legitimate",
                        1: "Fraudulent",
                    }
                )
            )

            result_df["Risk Level"] = (
                result_df["Fraud Probability"].apply(
                    assign_risk_level
                )
            )

            total_uploaded = len(result_df)
            predicted_fraud = int(
                result_df["Prediction"].sum()
            )
            predicted_legitimate = (
                total_uploaded - predicted_fraud
            )

            predicted_fraud_rate = (
                predicted_fraud / total_uploaded * 100
                if total_uploaded > 0
                else 0
            )

            st.subheader("Prediction Summary")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Uploaded Transactions",
                f"{total_uploaded:,}",
            )

            col2.metric(
                "Predicted Fraud",
                f"{predicted_fraud:,}",
            )

            col3.metric(
                "Predicted Legitimate",
                f"{predicted_legitimate:,}",
            )

            col4.metric(
                "Predicted Fraud Rate",
                f"{predicted_fraud_rate:.4f}%",
            )

            st.caption(
                f"Prediction model: {prediction_model_name} | "
                f"Threshold: {threshold:.2f}"
            )

            st.subheader("Prediction Results")

            st.dataframe(
                result_df[
                    [
                        "Time",
                        "Amount",
                        "Fraud Probability",
                        "Risk Level",
                        "Prediction Label",
                    ]
                ].head(100),
                use_container_width=True,
            )

            st.subheader("High-Risk / Fraudulent Transactions")

            flagged_df = (
                result_df[
                    result_df["Prediction"] == 1
                ]
                .sort_values(
                    by="Fraud Probability",
                    ascending=False,
                )
            )

            if flagged_df.empty:
                st.success(
                    """
                    No fraudulent transactions were detected
                    using the selected threshold.
                    """
                )

            else:
                st.warning(
                    f"{len(flagged_df)} suspicious "
                    "transactions were detected."
                )

                st.dataframe(
                    flagged_df[
                        [
                            "Time",
                            "Amount",
                            "Fraud Probability",
                            "Risk Level",
                            "Prediction Label",
                        ]
                    ].head(100),
                    use_container_width=True,
                )

            if "Class" in uploaded_df.columns:
                st.subheader("Evaluation Against Actual Labels")

                y_actual = (
                    uploaded_df["Class"]
                    .astype(int)
                    .to_numpy()
                )

                metrics = calculate_prediction_metrics(
                    y_true=y_actual,
                    y_pred=prediction,
                    y_probability=fraud_probability,
                )

                evaluation_results = pd.DataFrame(
                    [
                        {
                            "Model": prediction_model_name,
                            "Threshold": threshold,
                            **metrics,
                        }
                    ]
                )

                display_columns = [
                    "Model",
                    "Threshold",
                    "Accuracy",
                    "Precision",
                    "Recall",
                    "F1-score",
                    "ROC-AUC",
                    "PR-AUC",
                    "Specificity",
                    "False Positive Rate",
                    "False Negative Rate",
                    "True Negative",
                    "False Positive",
                    "False Negative",
                    "True Positive",
                ]

                st.dataframe(
                    evaluation_results[
                        display_columns
                    ].round(4),
                    use_container_width=True,
                )

                metric1, metric2, metric3 = st.columns(3)

                metric1.metric(
                    "Frauds Detected",
                    f"{metrics['True Positive']:,}",
                )

                metric2.metric(
                    "Frauds Missed",
                    f"{metrics['False Negative']:,}",
                )

                metric3.metric(
                    "False Alerts",
                    f"{metrics['False Positive']:,}",
                )

            csv_output = (
                result_df.to_csv(
                    index=False
                ).encode("utf-8")
            )

            safe_model_name = (
                prediction_model_name
                .lower()
                .replace(" ", "_")
            )

            st.download_button(
                label="Download Prediction Results as CSV",
                data=csv_output,
                file_name=(
                    f"{safe_model_name}"
                    "_prediction_results.csv"
                ),
                mime="text/csv",
            )


# ============================================================
# Page 7: Anomaly Detection Analysis
# ============================================================

elif page == "Anomaly Detection Analysis":
    st.header("Anomaly Detection Analysis")

    st.write(
        """
        This section presents an additional anomaly detection
        analysis using Isolation Forest. Unlike the supervised
        fraud detection models, Isolation Forest does not use the
        fraud label during training. Instead, it identifies
        unusual transaction patterns based on feature behaviour.
        """
    )

    st.info(
        """
        In this prototype, anomaly detection is treated as an
        additional analysis module. The main project remains
        focused on supervised fraud detection using local,
        centralized and federated learning models.
        """
    )

    if isolation_forest_results is None:
        st.error(
            """
            results/isolation_forest_results.csv was not found.
            Please run src/anomaly_detection.py first.
            """
        )

    else:
        st.subheader("Isolation Forest Summary Results")

        st.dataframe(
            isolation_forest_results,
            use_container_width=True,
        )

        row = isolation_forest_results.iloc[0]

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Precision", f"{row['Precision']:.4f}")
        col2.metric("Recall", f"{row['Recall']:.4f}")
        col3.metric("F1-score", f"{row['F1-score']:.4f}")
        col4.metric("PR-AUC", f"{row['PR-AUC']:.4f}")

        col5, col6, col7, col8 = st.columns(4)

        col5.metric(
            "Actual Fraud Count",
            f"{int(row['Actual Fraud Count']):,}",
        )

        col6.metric(
            "Predicted Anomalies",
            f"{int(row['Predicted Anomaly Count']):,}",
        )

        col7.metric(
            "Frauds Detected",
            f"{int(row['True Positive']):,}",
        )

        col8.metric(
            "False Alerts",
            f"{int(row['False Positive']):,}",
        )

        st.subheader("Interpretation")

        st.markdown(
            """
            - Isolation Forest identifies transactions that appear
              unusual compared with the overall transaction pattern.
            - It is an unsupervised anomaly detection method, so it
              does not use the fraud label during training.
            - The known fraud label is used only after prediction to
              evaluate whether the detected anomalies match actual
              fraudulent transactions.
            - This module supports the financial anomaly analysis
              aspect of the project.
            """
        )

    if isolation_forest_predictions is None:
        st.warning(
            """
            Transaction-level anomaly predictions are not available.
            Please run src/anomaly_detection.py first.
            """
        )

    else:
        st.subheader("Top Anomalous Transactions")

        required_display_columns = [
            "Time",
            "Amount",
            "Actual Class",
            "Anomaly Score",
            "Anomaly Label",
        ]

        available_display_columns = [
            column
            for column in required_display_columns
            if column in isolation_forest_predictions.columns
        ]

        st.dataframe(
            isolation_forest_predictions[
                available_display_columns
            ].head(100),
            use_container_width=True,
        )

        st.subheader("Anomaly Score Distribution")

        if "Anomaly Score" in isolation_forest_predictions.columns:
            fig, ax = plt.subplots(figsize=(10, 5))

            ax.hist(
                isolation_forest_predictions["Anomaly Score"],
                bins=50,
            )

            ax.set_title(
                "Isolation Forest Anomaly Score Distribution"
            )

            ax.set_xlabel("Anomaly Score")
            ax.set_ylabel("Transaction Count")

            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        else:
            st.warning(
                "Anomaly Score column is not available."
            )

        st.subheader("Download Anomaly Prediction Results")

        csv_output = (
            isolation_forest_predictions.to_csv(
                index=False
            ).encode("utf-8")
        )

        st.download_button(
            label="Download Isolation Forest Predictions",
            data=csv_output,
            file_name="isolation_forest_predictions.csv",
            mime="text/csv",
        )