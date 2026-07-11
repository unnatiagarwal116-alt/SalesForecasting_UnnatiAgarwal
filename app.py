
# ============================================================
# TASK 7: INTERACTIVE SALES FORECASTING DASHBOARD
# ============================================================

# Import required libraries
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing


# ------------------------------------------------------------
# PAGE CONFIGURATION
# ------------------------------------------------------------

st.set_page_config(
    page_title="Sales Forecasting Dashboard",
    page_icon="📊",
    layout="wide"
)


# ------------------------------------------------------------
# LOAD AND CLEAN DATA
# ------------------------------------------------------------

@st.cache_data
def load_data():

    # Load the Superstore sales dataset
    data = pd.read_csv("train.csv")

    # Remove unnecessary spaces from column names
    data.columns = data.columns.str.strip()

    # Convert Order Date into datetime format
    data["Order Date"] = pd.to_datetime(
        data["Order Date"],
        dayfirst=True,
        errors="coerce"
    )

    # Convert Sales into numeric format
    data["Sales"] = pd.to_numeric(
        data["Sales"],
        errors="coerce"
    )

    # Remove records with missing dates or sales
    data = data.dropna(
        subset=["Order Date", "Sales"]
    )

    # Create additional time columns
    data["Year"] = data["Order Date"].dt.year
    data["Month"] = data["Order Date"].dt.to_period("M").astype(str)

    return data


df = load_data()


# ------------------------------------------------------------
# SIDEBAR NAVIGATION
# ------------------------------------------------------------

st.sidebar.title("Dashboard Navigation")

selected_page = st.sidebar.radio(
    "Select Page",
    [
        "Sales Overview",
        "Forecast Explorer",
        "Anomaly Report",
        "Product Demand Segments"
    ]
)

st.sidebar.markdown("---")

st.sidebar.write(
    "Interactive Sales Forecasting and "
    "Inventory Planning Dashboard"
)


# ============================================================
# PAGE 1: SALES OVERVIEW DASHBOARD
# ============================================================

if selected_page == "Sales Overview":

    st.title("Page 1 — Sales Overview Dashboard")

    st.write(
        "This page presents historical sales performance "
        "by year, month, region and category."
    )

    # --------------------------------------------------------
    # KPI METRICS
    # --------------------------------------------------------

    total_sales = df["Sales"].sum()
    average_sales = df["Sales"].mean()
    total_records = len(df)
    total_regions = df["Region"].nunique()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Sales",
        f"${total_sales:,.2f}"
    )

    col2.metric(
        "Average Sales",
        f"${average_sales:,.2f}"
    )

    col3.metric(
        "Total Records",
        f"{total_records:,}"
    )

    col4.metric(
        "Regions",
        total_regions
    )

    st.markdown("---")

    # --------------------------------------------------------
    # INTERACTIVE FILTERS
    # --------------------------------------------------------

    st.subheader("Interactive Filters")

    filter_col1, filter_col2 = st.columns(2)

    region_options = sorted(
        df["Region"].dropna().unique()
    )

    category_options = sorted(
        df["Category"].dropna().unique()
    )

    selected_regions = filter_col1.multiselect(
        "Select Region",
        options=region_options,
        default=region_options
    )

    selected_categories = filter_col2.multiselect(
        "Select Category",
        options=category_options,
        default=category_options
    )

    # Filter data according to selections
    filtered_df = df[
        df["Region"].isin(selected_regions)
        & df["Category"].isin(selected_categories)
    ].copy()

    if filtered_df.empty:
        st.warning(
            "No data is available for the selected filters."
        )
        st.stop()

    # --------------------------------------------------------
    # TOTAL SALES BY YEAR
    # --------------------------------------------------------

    yearly_sales = (
        filtered_df
        .groupby("Year", as_index=False)["Sales"]
        .sum()
        .sort_values("Year")
    )

    yearly_chart = px.bar(
        yearly_sales,
        x="Year",
        y="Sales",
        title="Total Sales by Year",
        labels={
            "Year": "Year",
            "Sales": "Total Sales"
        }
    )

    yearly_chart.update_xaxes(
        type="category"
    )

    st.plotly_chart(
        yearly_chart,
        use_container_width=True
    )

    # --------------------------------------------------------
    # MONTHLY SALES TREND
    # --------------------------------------------------------

    monthly_sales = (
        filtered_df
        .set_index("Order Date")
        .resample("MS")["Sales"]
        .sum()
        .reset_index()
    )

    monthly_chart = px.line(
        monthly_sales,
        x="Order Date",
        y="Sales",
        markers=True,
        title="Monthly Sales Trend",
        labels={
            "Order Date": "Month",
            "Sales": "Monthly Sales"
        }
    )

    monthly_chart.update_layout(
        hovermode="x unified"
    )

    st.plotly_chart(
        monthly_chart,
        use_container_width=True
    )

    # --------------------------------------------------------
    # SALES BY REGION AND CATEGORY
    # --------------------------------------------------------

    region_category_sales = (
        filtered_df
        .groupby(
            ["Region", "Category"],
            as_index=False
        )["Sales"]
        .sum()
    )

    region_category_chart = px.bar(
        region_category_sales,
        x="Region",
        y="Sales",
        color="Category",
        barmode="group",
        title="Sales by Region and Category",
        labels={
            "Sales": "Total Sales"
        }
    )

    st.plotly_chart(
        region_category_chart,
        use_container_width=True
    )

    # Display summary data
    st.subheader("Region and Category Sales Table")

    st.dataframe(
        region_category_sales.sort_values(
            "Sales",
            ascending=False
        ),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# PAGE 2: FORECAST EXPLORER
# ============================================================

elif selected_page == "Forecast Explorer":

    st.title("Page 2 — Forecast Explorer")

    st.write(
        "Select a category or region and generate a sales "
        "forecast for the next 1, 2 or 3 months."
    )

    # --------------------------------------------------------
    # USER INPUTS
    # --------------------------------------------------------

    selection_type = st.selectbox(
        "Select Forecast Type",
        ["Category", "Region"]
    )

    available_values = sorted(
        df[selection_type].dropna().unique()
    )

    selected_value = st.selectbox(
        f"Select {selection_type}",
        available_values
    )

    forecast_horizon = st.select_slider(
        "Select Forecast Horizon",
        options=[1, 2, 3],
        value=3,
        format_func=lambda value: f"{value} month(s) ahead"
    )

    # Filter data using the selected input
    forecast_data = df[
        df[selection_type] == selected_value
    ].copy()

    # Convert sales into monthly time-series data
    monthly_series = (
        forecast_data
        .set_index("Order Date")
        .resample("MS")["Sales"]
        .sum()
        .asfreq("MS", fill_value=0)
    )

    st.subheader(
        f"Sales Forecast for {selected_value}"
    )

    if len(monthly_series) < 10:

        st.error(
            "There are not enough monthly observations "
            "to create the forecast."
        )

    else:

        try:
            # Use the last 6 months for model testing
            test_size = min(
                6,
                max(3, len(monthly_series) // 5)
            )

            training_data = monthly_series.iloc[:-test_size]
            testing_data = monthly_series.iloc[-test_size:]

            # Train an Exponential Smoothing forecasting model
            validation_model = ExponentialSmoothing(
                training_data,
                trend="add",
                seasonal=None,
                initialization_method="estimated"
            ).fit()

            testing_predictions = validation_model.forecast(
                test_size
            )

            # Calculate model evaluation metrics
            mae = mean_absolute_error(
                testing_data,
                testing_predictions
            )

            rmse = np.sqrt(
                mean_squared_error(
                    testing_data,
                    testing_predictions
                )
            )

            # Train the final model using all available data
            final_model = ExponentialSmoothing(
                monthly_series,
                trend="add",
                seasonal=None,
                initialization_method="estimated"
            ).fit()

            future_forecast = final_model.forecast(
                forecast_horizon
            )

            # Sales forecasts cannot be negative
            future_forecast = future_forecast.clip(
                lower=0
            )

            # Calculate an approximate confidence range
            forecast_errors = (
                testing_data.values
                - testing_predictions.values
            )

            error_standard_deviation = np.std(
                forecast_errors
            )

            lower_forecast = (
                future_forecast
                - 1.96 * error_standard_deviation
            ).clip(lower=0)

            upper_forecast = (
                future_forecast
                + 1.96 * error_standard_deviation
            )

            # ------------------------------------------------
            # CREATE FORECAST CHART
            # ------------------------------------------------

            forecast_chart = go.Figure()

            forecast_chart.add_trace(
                go.Scatter(
                    x=monthly_series.index,
                    y=monthly_series.values,
                    mode="lines+markers",
                    name="Historical Sales"
                )
            )

            forecast_chart.add_trace(
                go.Scatter(
                    x=future_forecast.index,
                    y=future_forecast.values,
                    mode="lines+markers",
                    name="Forecast Sales"
                )
            )

            forecast_chart.add_trace(
                go.Scatter(
                    x=future_forecast.index,
                    y=upper_forecast.values,
                    mode="lines",
                    line=dict(width=0),
                    showlegend=False,
                    hoverinfo="skip"
                )
            )

            forecast_chart.add_trace(
                go.Scatter(
                    x=future_forecast.index,
                    y=lower_forecast.values,
                    mode="lines",
                    line=dict(width=0),
                    fill="tonexty",
                    name="Approximate 95% Confidence Range",
                    hoverinfo="skip"
                )
            )

            forecast_chart.update_layout(
                title=(
                    f"{forecast_horizon}-Month Forecast "
                    f"for {selected_value}"
                ),
                xaxis_title="Month",
                yaxis_title="Sales",
                hovermode="x unified"
            )

            st.plotly_chart(
                forecast_chart,
                use_container_width=True
            )

            # ------------------------------------------------
            # DISPLAY MAE AND RMSE
            # ------------------------------------------------

            metric_col1, metric_col2 = st.columns(2)

            metric_col1.metric(
                "MAE",
                f"${mae:,.2f}"
            )

            metric_col2.metric(
                "RMSE",
                f"${rmse:,.2f}"
            )

            st.caption(
                "Lower MAE and RMSE values indicate "
                "better forecast performance."
            )

            # ------------------------------------------------
            # FORECAST OUTPUT TABLE
            # ------------------------------------------------

            forecast_table = pd.DataFrame({
                "Forecast Month": future_forecast.index,
                "Forecast Sales": future_forecast.values,
                "Lower Range": lower_forecast.values,
                "Upper Range": upper_forecast.values
            })

            forecast_table[
                [
                    "Forecast Sales",
                    "Lower Range",
                    "Upper Range"
                ]
            ] = forecast_table[
                [
                    "Forecast Sales",
                    "Lower Range",
                    "Upper Range"
                ]
            ].round(2)

            st.subheader("Forecast Output")

            st.dataframe(
                forecast_table,
                use_container_width=True,
                hide_index=True
            )

        except Exception as error:

            st.error(
                f"Forecasting error: {error}"
            )


# ============================================================
# PAGE 3: ANOMALY REPORT
# ============================================================

elif selected_page == "Anomaly Report":

    st.title("Page 3 — Anomaly Report")

    st.write(
        "This page identifies unusual monthly sales values "
        "using the Isolation Forest algorithm."
    )

    # Aggregate sales by month
    anomaly_data = (
        df
        .set_index("Order Date")
        .resample("MS")["Sales"]
        .sum()
        .reset_index()
    )

    # Apply the Isolation Forest anomaly detection model
    anomaly_model = IsolationForest(
        contamination=0.08,
        random_state=42
    )

    anomaly_data["Anomaly"] = (
        anomaly_model.fit_predict(
            anomaly_data[["Sales"]]
        )
    )

    anomaly_data["Status"] = np.where(
        anomaly_data["Anomaly"] == -1,
        "Anomaly",
        "Normal"
    )

    detected_anomalies = anomaly_data[
        anomaly_data["Anomaly"] == -1
    ].copy()

    # --------------------------------------------------------
    # ANOMALY CHART
    # --------------------------------------------------------

    anomaly_chart = go.Figure()

    anomaly_chart.add_trace(
        go.Scatter(
            x=anomaly_data["Order Date"],
            y=anomaly_data["Sales"],
            mode="lines+markers",
            name="Monthly Sales"
        )
    )

    anomaly_chart.add_trace(
        go.Scatter(
            x=detected_anomalies["Order Date"],
            y=detected_anomalies["Sales"],
            mode="markers",
            marker=dict(
                size=14,
                symbol="x"
            ),
            name="Detected Anomaly"
        )
    )

    anomaly_chart.update_layout(
        title="Monthly Sales with Detected Anomalies",
        xaxis_title="Month",
        yaxis_title="Sales",
        hovermode="x unified"
    )

    st.plotly_chart(
        anomaly_chart,
        use_container_width=True
    )

    # Display anomaly count
    col1, col2 = st.columns(2)

    col1.metric(
        "Anomalies Detected",
        len(detected_anomalies)
    )

    col2.metric(
        "Anomaly Percentage",
        f"{len(detected_anomalies) / len(anomaly_data) * 100:.2f}%"
    )

    # Prepare anomaly table
    anomaly_table = detected_anomalies[
        ["Order Date", "Sales"]
    ].copy()

    anomaly_table["Order Date"] = (
        anomaly_table["Order Date"]
        .dt.strftime("%B %Y")
    )

    anomaly_table["Sales"] = (
        anomaly_table["Sales"].round(2)
    )

    anomaly_table = anomaly_table.rename(
        columns={
            "Order Date": "Anomaly Date",
            "Sales": "Sales Value"
        }
    )

    st.subheader(
        "Detected Anomaly Dates and Sales Values"
    )

    st.dataframe(
        anomaly_table.sort_values(
            "Sales Value",
            ascending=False
        ),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# PAGE 4: PRODUCT DEMAND SEGMENTS
# ============================================================

elif selected_page == "Product Demand Segments":

    st.title("Page 4 — Product Demand Segments")

    st.write(
        "This page groups product sub-categories into "
        "high, medium and low demand segments."
    )

    # --------------------------------------------------------
    # CREATE PRODUCT FEATURES
    # --------------------------------------------------------

    product_data = (
        df.groupby("Sub-Category")
        .agg(
            Total_Sales=("Sales", "sum"),
            Average_Sales=("Sales", "mean"),
            Number_of_Transactions=("Sales", "count"),
            Sales_Volatility=("Sales", "std")
        )
        .reset_index()
    )

    # Replace missing volatility values with zero
    product_data["Sales_Volatility"] = (
        product_data["Sales_Volatility"].fillna(0)
    )

    feature_columns = [
        "Total_Sales",
        "Average_Sales",
        "Number_of_Transactions",
        "Sales_Volatility"
    ]

    # Standardize clustering features
    scaler = StandardScaler()

    scaled_features = scaler.fit_transform(
        product_data[feature_columns]
    )

    # Apply K-Means clustering
    clustering_model = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    product_data["Cluster"] = (
        clustering_model.fit_predict(
            scaled_features
        )
    )

    # Rank clusters using average total sales
    cluster_ranking = (
        product_data
        .groupby("Cluster")["Total_Sales"]
        .mean()
        .sort_values()
        .index
        .tolist()
    )

    cluster_names = {
        cluster_ranking[0]: "Low Demand",
        cluster_ranking[1]: "Medium Demand",
        cluster_ranking[2]: "High Demand"
    }

    product_data["Demand Segment"] = (
        product_data["Cluster"]
        .map(cluster_names)
    )

    # --------------------------------------------------------
    # CLUSTER CHART
    # --------------------------------------------------------

    cluster_chart = px.scatter(
        product_data,
        x="Number_of_Transactions",
        y="Total_Sales",
        size="Average_Sales",
        color="Demand Segment",
        hover_name="Sub-Category",
        title="Product Demand Cluster Chart",
        labels={
            "Number_of_Transactions": "Number of Transactions",
            "Total_Sales": "Total Sales",
            "Average_Sales": "Average Sales"
        }
    )

    st.plotly_chart(
        cluster_chart,
        use_container_width=True
    )

    # --------------------------------------------------------
    # SUB-CATEGORY CLUSTER TABLE
    # --------------------------------------------------------

    cluster_table = product_data[
        [
            "Sub-Category",
            "Demand Segment",
            "Total_Sales",
            "Average_Sales",
            "Number_of_Transactions",
            "Sales_Volatility"
        ]
    ].copy()

    numeric_columns = [
        "Total_Sales",
        "Average_Sales",
        "Sales_Volatility"
    ]

    cluster_table[numeric_columns] = (
        cluster_table[numeric_columns].round(2)
    )

    st.subheader(
        "Sub-Categories and Their Demand Clusters"
    )

    st.dataframe(
        cluster_table.sort_values(
            "Total_Sales",
            ascending=False
        ),
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------------
    # STOCKING STRATEGIES
    # --------------------------------------------------------

    st.subheader("Recommended Stocking Strategies")

    st.success(
        """
        **High Demand:** Maintain higher safety stock and use
        frequent replenishment to reduce stock-out risk.
        """
    )

    st.info(
        """
        **Medium Demand:** Maintain standard reorder levels
        and review monthly sales movement regularly.
        """
    )

    st.warning(
        """
        **Low Demand:** Use smaller purchasing quantities
        and avoid unnecessary inventory accumulation.
        """
    )
