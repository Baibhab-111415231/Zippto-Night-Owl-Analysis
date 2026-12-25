
import io
import json
import zipfile
import requests
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Zippto | Night Owl Analysis",
    page_icon="🌙",
    layout="wide"
)

DATA_URL = "https://d2ufls9ug2ki79.cloudfront.net/uploaded/1797833337810-zippto_night_owl_v1.1.zip"
LAUNCH_DATE = pd.Timestamp("2026-09-28 00:00:00")

@st.cache_data
def load_data():
    response = requests.get(DATA_URL, timeout=60)
    response.raise_for_status()
    archive = zipfile.ZipFile(io.BytesIO(response.content))

    def read_csv(name):
        with archive.open(name) as f:
            return pd.read_csv(f)

    orders = read_csv("orders.csv")
    stores = read_csv("stores.csv")
    assignment = read_csv("experiment_assignment.csv")
    rider_cost = read_csv("cost_rider_by_hour.csv")

    clean = orders.copy()

    city_map = {
        "bengaluru": "Bengaluru", "bangalore": "Bengaluru",
        "blr": "Bengaluru", "mumbai": "Mumbai",
        "bombay": "Mumbai", "gurugram": "Gurugram",
        "gurgaon": "Gurugram", "hyderabad": "Hyderabad",
        "hyd": "Hyderabad"
    }
    clean["city"] = clean["city"].str.strip().str.lower().map(city_map)

    timestamps = clean["created_at"].astype(str)
    utc_mask = timestamps.str.endswith("Z")
    clean["created_at"] = pd.to_datetime(
        timestamps.str.replace("Z", "", regex=False),
        format="mixed"
    )
    clean.loc[utc_mask, "created_at"] += pd.Timedelta(hours=5, minutes=30)

    clean["priority"] = clean["source_system"].map(
        {"app": 0, "legacy_pos": 1}
    )
    clean = (
        clean.sort_values("priority")
        .drop_duplicates("order_id", keep="first")
        .drop(columns="priority")
    )

    refunds = clean[clean["status"] == "REFUNDED"].copy()
    refunds["parent_order_id"] = refunds["order_id"].str.replace(
        r"-R$", "", regex=True
    )
    refund_map = refunds.groupby("parent_order_id")["gmv"].sum()

    delivered = clean[
        (clean["status"] == "DELIVERED") & (~clean["is_test"])
    ].copy()
    delivered["refund_gmv"] = (
        delivered["order_id"].map(refund_map).fillna(0)
    )
    delivered["hour"] = delivered["created_at"].dt.hour
    delivered["hour_band"] = np.where(
        delivered["hour"].between(0, 3), "Night", "Day"
    )
    delivered["net_gmv"] = delivered["gmv"] + delivered["refund_gmv"]
    delivered["on_time"] = (
        delivered["delivered_minutes"] <= delivered["promised_minutes"]
    )

    since = delivered[delivered["created_at"] >= LAUNCH_DATE].copy()

    cm = since.merge(
        stores[["store_id", "night_enabled"]],
        on="store_id", how="left"
    ).merge(rider_cost, on="hour", how="left")

    cm["net_gmv"] = cm["gmv"] + cm["refund_gmv"]
    cm["net_revenue"] = (
        0.22 * (cm["net_gmv"] - cm["discount"]) + cm["delivery_fee"]
    )
    cm["variable_cost"] = cm["rider_cost_per_order"] + 7.0
    cm["store_cost_per_order"] = 0.0

    night = cm[cm["hour_band"] == "Night"].copy()
    night["order_date"] = night["created_at"].dt.date

    night_stores = stores[stores["night_enabled"]]
    dates = pd.date_range(
        LAUNCH_DATE, cm["created_at"].max().normalize(), freq="D"
    ).date

    counts = (
        night.groupby(["store_id", "order_date"])
        .size().rename("order_count").reset_index()
    )
    grid = pd.MultiIndex.from_product(
        [night_stores["store_id"], dates],
        names=["store_id", "order_date"]
    ).to_frame(index=False)
    grid = grid.merge(counts, how="left", on=["store_id", "order_date"])
    grid["order_count"] = grid["order_count"].fillna(0)
    
    grid["allocated_store_cost"] = np.where(
        grid["order_count"] > 0,
        2300 / grid["order_count"],
        0
    )
    
    night = night.merge(
        grid[["store_id", "order_date", "allocated_store_cost"]],
        on=["store_id", "order_date"],
        how="left"
    )
    
    cm.loc[
        cm["hour_band"] == "Night",
        "store_cost_per_order"
    ] = night["allocated_store_cost"].values

    cm["contribution_margin"] = (
        cm["net_revenue"] - cm["variable_cost"] -
        cm["store_cost_per_order"]
    )

    customer_metrics = cm.groupby("customer_id").agg(
        total_orders=("order_id", "count"),
        night_orders=("hour_band", lambda x: (x == "Night").sum()),
        total_revenue=("net_revenue", "sum"),
        total_cm=("contribution_margin", "sum")
    ).reset_index()

    experiment = assignment.merge(
        customer_metrics, on="customer_id", how="left"
    )
    metric_cols = [
        "total_orders", "night_orders", "total_revenue", "total_cm"
    ]
    experiment[metric_cols] = experiment[metric_cols].fillna(0)

    weekly = cm.copy()
    weekly["week_start"] = (
        weekly["created_at"].dt.to_period("W-SUN").dt.start_time
    )
    weekly_customer = weekly.groupby(
        ["customer_id", "week_start"]
    ).agg(
        night_orders=("hour_band", lambda x: (x == "Night").sum()),
        contribution=("contribution_margin", "sum")
    ).reset_index()

    weeks = sorted(weekly["week_start"].unique())
    full = pd.MultiIndex.from_product(
        [assignment["customer_id"], weeks],
        names=["customer_id", "week_start"]
    ).to_frame(index=False)
    full = full.merge(assignment, on="customer_id", how="left")
    full = full.merge(
        weekly_customer, on=["customer_id", "week_start"], how="left"
    )
    full[["night_orders", "contribution"]] = full[
        ["night_orders", "contribution"]
    ].fillna(0)

    return delivered, since, cm, experiment, full, grid


try:
    delivered, since, cm, experiment, weekly, store_grid = load_data()
except Exception as e:
    st.error(f"Could not load or process the challenge dataset: {e}")
    st.stop()

st.title("🌙 Zippto Night Owl Analysis")
st.caption("Night-time delivery performance, unit economics and experiment analysis | 28 Sep – 22 Nov 2026")

cities = ["All cities"] + sorted(since["city"].dropna().unique())
selected_city = st.sidebar.selectbox("City filter", cities)
period = since if selected_city == "All cities" else since[since["city"] == selected_city]
cm_period = cm if selected_city == "All cities" else cm[cm["city"] == selected_city]

st.sidebar.markdown("---")
st.sidebar.caption("Night = 00:00–03:59 IST")
st.sidebar.caption("Analysis starts 28 September 2026")

night_orders = period[period["hour_band"] == "Night"]
day_orders = period[period["hour_band"] == "Day"]

total_orders = len(period)
night_share = len(night_orders) / total_orders * 100 if total_orders else 0
night_cm = cm_period[cm_period["hour_band"] == "Night"]["contribution_margin"].mean()
day_cm = cm_period[cm_period["hour_band"] == "Day"]["contribution_margin"].mean()

a, b, c, d = st.columns(4)
a.metric("Delivered orders", f"{total_orders:,}")
b.metric("Night order share", f"{night_share:.2f}%")
c.metric("Night AOV", f"₹{night_orders['gmv'].mean():,.2f}" if len(night_orders) else "—")
d.metric("Night CM / order", f"₹{night_cm:,.2f}" if pd.notna(night_cm) else "—")

tab1, tab2, tab3, tab4 = st.tabs([
    "Performance", "City economics", "Customers & refunds", "Experiment"
])

with tab1:
    st.subheader("Day vs night performance")
    performance = period.groupby("hour_band").agg(
        Orders=("order_id", "count"),
        AOV=("gmv", "mean"),
        On_time=("on_time", "mean")
    ).reset_index()
    performance["On-time delivery (%)"] = performance["On_time"] * 100
    st.dataframe(
        performance[["hour_band", "Orders", "AOV", "On-time delivery (%)"]]
        .rename(columns={"hour_band": "Period"}),
        use_container_width=True, hide_index=True
    )
    fig = px.bar(
        performance, x="hour_band", y="Orders",
        title="Delivered orders: day vs night",
        text_auto=True
    )
    st.plotly_chart(fig, use_container_width=True)

    cm_summary = cm_period.groupby("hour_band").agg(
        Orders=("order_id", "count"),
        Total_contribution=("contribution_margin", "sum"),
        CM_per_order=("contribution_margin", "mean")
    ).reset_index()
    st.subheader("Contribution margin")
    st.dataframe(cm_summary, use_container_width=True, hide_index=True)

with tab2:
    st.subheader("City performance since launch")
    city_gmv = since.groupby("city")["net_gmv"].sum().reset_index()
    city_gmv = city_gmv.sort_values("net_gmv", ascending=False)
    st.plotly_chart(
        px.bar(city_gmv, x="city", y="net_gmv",
               title="Net GMV by city (₹)", text_auto=".2s"),
        use_container_width=True
    )

    city_cm = cm[cm["hour_band"] == "Night"].groupby("city").agg(
        Night_orders=("order_id", "count"),
        Total_contribution=("contribution_margin", "sum"),
        CM_per_order=("contribution_margin", "mean")
    ).reset_index().sort_values("CM_per_order")
    st.subheader("Night contribution by city")
    st.dataframe(city_cm, use_container_width=True, hide_index=True)
    st.plotly_chart(
        px.bar(city_cm, x="city", y="CM_per_order",
               title="Night contribution per order by city (₹)"),
        use_container_width=True
    )

with tab3:
    st.subheader("Night customer retention")
    counts = night_orders.groupby("customer_id").size()
    unique_customers = len(counts)
    repeat_customers = int((counts >= 2).sum())
    repeat_rate = repeat_customers / unique_customers * 100 if unique_customers else 0

    x, y, z = st.columns(3)
    x.metric("Unique night customers", f"{unique_customers:,}")
    y.metric("Repeat night customers", f"{repeat_customers:,}")
    z.metric("Repeat customer rate", f"{repeat_rate:.2f}%")

    refund_data = period.assign(
        refunded_gmv=period["refund_gmv"].abs()
    ).groupby("hour_band").agg(
        GMV=("gmv", "sum"),
        Refunded_GMV=("refunded_gmv", "sum")
    ).reset_index()
    refund_data["Refund rate (%)"] = (
        refund_data["Refunded_GMV"] / refund_data["GMV"] * 100
    )
    st.subheader("Refund rate by GMV")
    st.dataframe(refund_data, use_container_width=True, hide_index=True)

with tab4:
    st.subheader("Free-delivery experiment")
    summary = experiment.groupby("experiment_group").agg(
        Assigned_customers=("customer_id", "count"),
        Night_customers=("night_orders", lambda x: (x > 0).sum()),
        Avg_night_orders=("night_orders", "mean"),
        Avg_total_orders=("total_orders", "mean"),
        Avg_revenue=("total_revenue", "mean"),
        Avg_contribution=("total_cm", "mean")
    ).reset_index()
    summary["Night conversion (%)"] = (
        summary["Night_customers"] / summary["Assigned_customers"] * 100
    )
    st.dataframe(summary, use_container_width=True, hide_index=True)

    weekly_summary = weekly.groupby(
        ["week_start", "experiment_group"]
    ).agg(
        Avg_night_orders=("night_orders", "mean"),
        Avg_contribution=("contribution", "mean")
    ).reset_index()
    st.plotly_chart(
        px.line(
            weekly_summary, x="week_start", y="Avg_night_orders",
            color="experiment_group", markers=True,
            title="Weekly average night orders per assigned customer"
        ),
        use_container_width=True
    )
    st.plotly_chart(
        px.line(
            weekly_summary, x="week_start", y="Avg_contribution",
            color="experiment_group", markers=True,
            title="Weekly contribution per assigned customer (₹)"
        ),
        use_container_width=True
    )

st.markdown("---")
st.caption("Source: Zippto Night Owl challenge dataset. All monetary values are in INR.")
