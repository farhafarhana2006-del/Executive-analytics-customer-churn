from pathlib import Path
import re

import pandas as pd
import plotly.express as px
import streamlit as st


st.set_page_config(
    page_title="Customer Churn & Revenue Risk",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem;}
    [data-testid="stMetric"] {
        background: #F6F8FC;
        border: 1px solid #E2E8F0;
        padding: 1rem 1.1rem;
        border-radius: 0.8rem;
    }
    [data-testid="stMetricLabel"] {font-size: 0.9rem;}
    div[data-testid="stPlotlyChart"] {border: 1px solid #E8EDF4; border-radius: 0.7rem;}
    @media (max-width: 760px) {
        [data-testid="stHorizontalBlock"] {flex-wrap: wrap;}
        [data-testid="column"] {min-width: 100% !important;}
    }
    </style>
    """,
    unsafe_allow_html=True,
)

DATA_FILE = Path(__file__).with_name("customer_churn_sample.csv")
MIN_INSIGHT_SAMPLE_SIZE = 5
CHURN_LABELS = {
    "yes": "Churned",
    "churn": "Churned",
    "churned": "Churned",
    "true": "Churned",
    "1": "Churned",
    "left": "Churned",
    "cancelled": "Churned",
    "canceled": "Churned",
    "no": "Retained",
    "retained": "Retained",
    "active": "Retained",
    "false": "Retained",
    "0": "Retained",
    "stay": "Retained",
}
STATUS_COLORS = {"Retained": "#0F766E", "Churned": "#C2413B"}


def normalized_name(name: object) -> str:
    """Normalize a column name so common spelling/case differences can be matched."""
    return re.sub(r"[^a-z0-9]", "", str(name).casefold())


def find_column(columns: list[object], candidates: tuple[str, ...]) -> object | None:
    candidate_names = {normalized_name(candidate) for candidate in candidates}
    return next(
        (column for column in columns if normalized_name(column) in candidate_names),
        None,
    )


def format_number(value: float | int) -> str:
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def tenure_group(tenure: float) -> str:
    if tenure <= 6:
        return "0–6 months"
    if tenure <= 12:
        return "7–12 months"
    if tenure <= 24:
        return "13–24 months"
    if tenure <= 48:
        return "25–48 months"
    return "49+ months"


def category_insight(summary: pd.DataFrame, category_name: str) -> str:
    """Describe the highest observed category only when its sample is large enough."""
    if summary.empty:
        return f"No {category_name.lower()} comparison is available for this selection."

    comparable = summary.loc[summary["Eligible"] >= MIN_INSIGHT_SAMPLE_SIZE]
    if comparable.empty:
        return (
            f"No {category_name.lower()} has at least {MIN_INSIGHT_SAMPLE_SIZE} eligible "
            "customers, so a highest-rate conclusion would be unreliable."
        )

    highest_rate = comparable["Churn rate (%)"].max()
    leaders = comparable.loc[comparable["Churn rate (%)"] == highest_rate]
    leader_text = ", ".join(
        f"**{row['Category']}** ({row['Churn rate (%)']:.1f}%, "
        f"{row['Churned']:.0f}/{row['Eligible']:.0f} customers)"
        for _, row in leaders.iterrows()
    )
    return (
        f"Highest observed churn by {category_name.lower()}, among categories with "
        f"at least {MIN_INSIGHT_SAMPLE_SIZE} customers: {leader_text}. "
        "This is descriptive, not proof of cause."
    )


st.title("Customer Churn & Revenue Risk")
st.caption(
    "A decision-ready view of customer retention, contract patterns, tenure and "
    "estimated recurring charges associated with churn."
)
st.caption("EdVyro sample dataset · Interactive portfolio dashboard")

if not DATA_FILE.is_file():
    st.error(
        "The dataset file customer_churn_sample.csv is missing. Download it from "
        "https://edvyro.in/datasets/customer_churn_sample.csv and place it next to app.py."
    )
    st.stop()

try:
    source_data = pd.read_csv(DATA_FILE)
except (UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError) as error:
    st.error(f"Could not read customer_churn_sample.csv as a valid CSV: {error}")
    st.stop()

if source_data.empty:
    st.error("The dataset is empty. Add customer records to customer_churn_sample.csv.")
    st.stop()

source_columns = list(source_data.columns)
customer_id_column = find_column(
    source_columns, ("CustomerID", "CustomerId", "Customer ID", "ClientID")
)
churn_column = find_column(source_columns, ("Churn", "ChurnStatus", "Churn Status"))
tenure_column = find_column(
    source_columns, ("TenureMonths", "Tenure", "CustomerTenure", "MonthsTenure")
)
contract_column = find_column(
    source_columns, ("ContractType", "Contract", "Contract Type")
)
payment_column = find_column(
    source_columns, ("PaymentMethod", "Payment", "Payment Method")
)
monthly_charges_column = find_column(
    source_columns, ("MonthlyCharges", "MonthlyCharge", "Monthly Revenue")
)
total_charges_column = find_column(
    source_columns, ("TotalCharges", "TotalCharge", "Total Revenue")
)

if churn_column is None:
    st.error(
        "A churn-status column was not found. Expected a column such as Churn or "
        "ChurnStatus. Available columns: " + ", ".join(map(str, source_columns))
    )
    st.stop()

data = source_data.copy()
for column in data.select_dtypes(include=["object", "string"]).columns:
    data[column] = data[column].map(
        lambda value: value.strip() if isinstance(value, str) else value
    ).replace("", pd.NA)
cleaned_source_missing_counts = data.isna().sum()

exact_duplicate_count = int(data.duplicated().sum())
if exact_duplicate_count:
    data = data.drop_duplicates().copy()

duplicate_customer_rows = 0
missing_customer_id_rows = 0
if customer_id_column is not None:
    missing_customer_id_rows = int(data[customer_id_column].isna().sum())
    data = data.loc[data[customer_id_column].notna()].copy()
    duplicate_customer_rows = int(data.duplicated(subset=[customer_id_column]).sum())
    if duplicate_customer_rows:
        data = data.drop_duplicates(subset=[customer_id_column], keep="first").copy()

if tenure_column is not None:
    data[tenure_column] = pd.to_numeric(data[tenure_column], errors="coerce")
    data.loc[data[tenure_column] < 0, tenure_column] = pd.NA
if monthly_charges_column is not None:
    data[monthly_charges_column] = pd.to_numeric(
        data[monthly_charges_column], errors="coerce"
    )
if total_charges_column is not None:
    data[total_charges_column] = pd.to_numeric(
        data[total_charges_column], errors="coerce"
    )

numeric_invalid_counts: dict[object, int] = {}
for numeric_column in (tenure_column, monthly_charges_column, total_charges_column):
    if numeric_column is not None:
        data.loc[data[numeric_column] < 0, numeric_column] = pd.NA
        numeric_invalid_counts[numeric_column] = int(data[numeric_column].isna().sum())

normalized_churn = data[churn_column].astype("string").str.casefold().str.strip()
data["_churn_status"] = normalized_churn.map(CHURN_LABELS)
missing_churn_count = int(data[churn_column].isna().sum())
unknown_churn_labels = sorted(
    data.loc[data["_churn_status"].isna(), churn_column]
    .dropna()
    .astype(str)
    .unique()
    .tolist()
)
eligible_data = data.loc[data["_churn_status"].notna()].copy()

if customer_id_column is None:
    st.warning(
        "No customer ID column was found. Customer-level unique counts and "
        "customer-based KPI rates cannot be verified; charts use eligible records."
    )
if missing_customer_id_rows or duplicate_customer_rows or exact_duplicate_count:
    st.warning(
        f"Data cleaning: removed {exact_duplicate_count} exact duplicate row(s), "
        f"{duplicate_customer_rows} later row(s) with duplicate customer IDs, and "
        f"{missing_customer_id_rows} row(s) without a customer ID. When customer "
        "IDs repeated, the first remaining record was kept."
    )

if unknown_churn_labels or missing_churn_count:
    st.warning(
        "Rows with missing or unrecognized churn labels are excluded from customer "
        "KPIs and charts. "
        f"Missing labels: {missing_churn_count}. "
        "Unrecognized labels: "
        + (", ".join(unknown_churn_labels) if unknown_churn_labels else "none")
    )
if eligible_data.empty:
    st.error(
        "No rows have a recognized churn label. Supported examples include Yes/No, "
        "Churned/Retained, and True/False. Check the values in the churn column."
    )
    st.stop()

with st.sidebar:
    st.header("Filters")
    contract_options = (
        sorted(eligible_data[contract_column].dropna().astype(str).unique().tolist())
        if contract_column is not None
        else []
    )
    contract_has_missing = (
        bool(eligible_data[contract_column].isna().any())
        if contract_column is not None
        else False
    )
    if contract_has_missing:
        contract_options.append("(Missing values)")
    payment_options = (
        sorted(eligible_data[payment_column].dropna().astype(str).unique().tolist())
        if payment_column is not None
        else []
    )
    payment_has_missing = (
        bool(eligible_data[payment_column].isna().any())
        if payment_column is not None
        else False
    )
    if payment_has_missing:
        payment_options.append("(Missing values)")
    tenure_values = (
        pd.to_numeric(eligible_data[tenure_column], errors="coerce").dropna()
        if tenure_column is not None
        else pd.Series(dtype="float64")
    )

    if st.button("Reset filters", use_container_width=True):
        for key in ("contract_filter", "payment_filter", "tenure_filter"):
            st.session_state.pop(key, None)
        st.rerun()

    selected_contracts: list[str] = []
    if contract_column is not None:
        selected_contracts = st.multiselect(
            "Contract type",
            options=contract_options,
            default=contract_options,
            key="contract_filter",
        )
    else:
        st.caption("Contract filter unavailable: no contract column was found.")

    selected_payments: list[str] = []
    if payment_column is not None:
        selected_payments = st.multiselect(
            "Payment method",
            options=payment_options,
            default=payment_options,
            key="payment_filter",
        )
    else:
        st.caption("Payment filter unavailable: no payment method column was found.")

    tenure_range: tuple[float, float] | None = None
    if tenure_column is not None and not tenure_values.empty:
        minimum_tenure = float(tenure_values.min())
        maximum_tenure = float(tenure_values.max())
        if minimum_tenure < maximum_tenure:
            tenure_range = st.slider(
                "Tenure range (months)",
                min_value=minimum_tenure,
                max_value=maximum_tenure,
                value=(minimum_tenure, maximum_tenure),
                key="tenure_filter",
            )
        else:
            tenure_range = (minimum_tenure, maximum_tenure)
            st.caption(f"Tenure is {format_number(minimum_tenure)} months for all rows.")
    else:
        st.caption("Tenure filter unavailable: no usable tenure values were found.")

    selected_contract_label = (
        ", ".join(selected_contracts) if selected_contracts else "None"
    )
    selected_payment_label = (
        ", ".join(selected_payments) if selected_payments else "None"
    )
    selected_tenure_label = (
        f"{format_number(tenure_range[0])}–{format_number(tenure_range[1])} months"
        if tenure_range is not None
        else "All available tenure"
    )
    st.divider()
    st.caption("**Selected filters**")
    st.caption(f"Contract: {selected_contract_label}")
    st.caption(f"Payment: {selected_payment_label}")
    st.caption(f"Tenure: {selected_tenure_label}")

filtered_data = eligible_data.copy()
if contract_column is not None:
    filtered_data = filtered_data.loc[
        (
            filtered_data[contract_column].astype("string").isin(selected_contracts)
            & filtered_data[contract_column].notna()
        )
        | (
            filtered_data[contract_column].isna()
            & ("(Missing values)" in selected_contracts)
        )
    ]
if payment_column is not None:
    filtered_data = filtered_data.loc[
        (
            filtered_data[payment_column].astype("string").isin(selected_payments)
            & filtered_data[payment_column].notna()
        )
        | (
            filtered_data[payment_column].isna()
            & ("(Missing values)" in selected_payments)
        )
    ]
if tenure_column is not None and tenure_range is not None:
    tenure_matches = filtered_data[tenure_column].between(
        tenure_range[0], tenure_range[1]
    )
    if (
        not tenure_values.empty
        and tenure_range[0] <= float(tenure_values.min())
        and tenure_range[1] >= float(tenure_values.max())
    ):
        tenure_matches = tenure_matches | filtered_data[tenure_column].isna()
    filtered_data = filtered_data.loc[tenure_matches]
if (
    tenure_column is not None
    and tenure_range is not None
    and (
        tenure_range[0] > float(tenure_values.min())
        or tenure_range[1] < float(tenure_values.max())
    )
    and filtered_data[tenure_column].isna().any()
):
    st.caption(
        "Records with missing or invalid tenure are excluded while the tenure "
        "range filter is active."
    )

if filtered_data.empty:
    st.info("No eligible customers match the selected filters. Adjust or reset them.")

customer_count: int | None = None
if customer_id_column is not None:
    customer_count = int(filtered_data[customer_id_column].nunique())

churn_count = int((filtered_data["_churn_status"] == "Churned").sum())
retained_count = int((filtered_data["_churn_status"] == "Retained").sum())
eligible_count = churn_count + retained_count
churn_rate = churn_count / eligible_count * 100 if eligible_count else None
retention_rate = retained_count / eligible_count * 100 if eligible_count else None

monthly_revenue_at_risk: float | None = None
if monthly_charges_column is not None:
    monthly_revenue_at_risk = float(
        filtered_data.loc[
            filtered_data["_churn_status"] == "Churned", monthly_charges_column
        ].sum(min_count=1)
    )
average_tenure: float | None = None
if tenure_column is not None:
    average_tenure = filtered_data[tenure_column].mean()

st.subheader("Business KPIs")
metric_columns = st.columns(5)
metric_columns[0].metric(
    "Total Customers",
    f"{customer_count:,}" if customer_count is not None else "N/A",
    help="Unique customer IDs in the filtered data. Requires a customer ID column.",
)
metric_columns[1].metric(
    "Churn Rate",
    f"{churn_rate:.1f}%" if churn_rate is not None and customer_count is not None else "N/A",
    help="Churned eligible customers divided by all eligible customers, times 100.",
)
metric_columns[2].metric(
    "Retention Rate",
    f"{retention_rate:.1f}%"
    if retention_rate is not None and customer_count is not None
    else "N/A",
    help="Retained eligible customers divided by all eligible customers, times 100.",
)
metric_columns[3].metric(
    "Revenue at Risk",
    f"{format_number(monthly_revenue_at_risk)} units/mo"
    if monthly_revenue_at_risk is not None and pd.notna(monthly_revenue_at_risk)
    else "N/A",
    help=(
        "Estimated recurring charges associated with churn: sum of monthly charges "
        "for churned customers. Not a confirmed financial loss; currency is unspecified."
    ),
)
metric_columns[4].metric(
    "Average Tenure",
    f"{average_tenure:.1f} months"
    if average_tenure is not None and pd.notna(average_tenure)
    else "N/A",
    help="Mean tenure in months for eligible customers in the filtered data.",
)

st.caption(
    f"**Eligible customers in this selection:** {eligible_count:,} · "
    f"Churned: {churn_count:,} · Retained: {retained_count:,}. "
    "Revenue at risk is estimated monthly recurring charges—not a confirmed loss. "
    "The dataset does not specify a currency."
)

if customer_id_column is None:
    st.info(
        "Customer ID is unavailable, so unique customer total and customer-based "
        "churn/retention KPIs are shown as N/A rather than inferred from row counts."
    )

left_chart, right_chart = st.columns(2)

with left_chart:
    st.subheader("Churned vs. retained customers")
    status_counts = (
        filtered_data["_churn_status"]
        .value_counts()
        .reindex(["Retained", "Churned"], fill_value=0)
        .rename_axis("Customer status")
        .reset_index(name="Customers")
    )
    status_counts["Share (%)"] = (
        status_counts["Customers"] / eligible_count * 100 if eligible_count else 0
    )
    status_figure = px.pie(
        status_counts,
        names="Customer status",
        values="Customers",
        color="Customer status",
        color_discrete_map=STATUS_COLORS,
        hole=0.55,
        custom_data=["Share (%)"],
        title="Share of eligible customers",
    )
    status_figure.update_traces(
        texttemplate="%{label}<br>%{value} (%{customdata[0]:.1f}%)",
        hovertemplate="%{label}: %{value} customers (%{customdata[0]:.1f}%)<extra></extra>",
    )
    status_figure.update_layout(showlegend=True)
    st.plotly_chart(status_figure, use_container_width=True)

with right_chart:
    st.subheader("Churn rate by contract type")
    if contract_column is None:
        st.info("This chart needs a contract type column.")
    else:
        contract_summary = (
            filtered_data.groupby(contract_column, dropna=False)
            .agg(
                Eligible=("_churn_status", "size"),
                Churned=("_churn_status", lambda values: (values == "Churned").sum()),
            )
            .reset_index()
            .rename(columns={contract_column: "Contract type"})
        )
        contract_summary["Churn rate (%)"] = (
            contract_summary["Churned"] / contract_summary["Eligible"] * 100
        )
        contract_summary["Rate label"] = contract_summary.apply(
            lambda row: (
                f"{row['Churn rate (%)']:.1f}% "
                f"({row['Churned']:.0f}/{row['Eligible']:.0f})"
            ),
            axis=1,
        )
        contract_figure = px.bar(
            contract_summary,
            x="Contract type",
            y="Churn rate (%)",
            color_discrete_sequence=["#2563EB"],
            text="Rate label",
            custom_data=["Eligible", "Churned"],
            title="Churn rate by contract type",
        )
        contract_figure.update_traces(
            hovertemplate=(
                "%{x}<br>Churn rate: %{y:.1f}%"
                "<br>Churned: %{customdata[1]:.0f}"
                "<br>Eligible customers: %{customdata[0]:.0f}<extra></extra>"
            )
        )
        contract_figure.update_layout(
            yaxis_title="Churn rate (%)",
            xaxis_title="",
            yaxis_range=[0, 100],
        )
        st.plotly_chart(contract_figure, use_container_width=True)

lower_left, lower_right = st.columns(2)

with lower_left:
    st.subheader("Churn rate by payment method")
    if payment_column is None:
        st.info("This chart needs a payment method column.")
    else:
        payment_summary = (
            filtered_data.groupby(payment_column, dropna=False)
            .agg(
                Eligible=("_churn_status", "size"),
                Churned=("_churn_status", lambda values: (values == "Churned").sum()),
            )
            .reset_index()
            .rename(columns={payment_column: "Payment method"})
        )
        payment_summary["Churn rate (%)"] = (
            payment_summary["Churned"] / payment_summary["Eligible"] * 100
        )
        payment_summary["Rate label"] = payment_summary.apply(
            lambda row: (
                f"{row['Churn rate (%)']:.1f}% "
                f"({row['Churned']:.0f}/{row['Eligible']:.0f})"
            ),
            axis=1,
        )
        payment_figure = px.bar(
            payment_summary,
            x="Payment method",
            y="Churn rate (%)",
            color_discrete_sequence=["#7C3AED"],
            text="Rate label",
            custom_data=["Eligible", "Churned"],
            title="Churn rate by payment method",
        )
        payment_figure.update_traces(
            hovertemplate=(
                "%{x}<br>Churn rate: %{y:.1f}%"
                "<br>Churned: %{customdata[1]:.0f}"
                "<br>Eligible customers: %{customdata[0]:.0f}<extra></extra>"
            )
        )
        payment_figure.update_layout(
            yaxis_title="Churn rate (%)",
            xaxis_title="",
            yaxis_range=[0, 100],
        )
        st.plotly_chart(payment_figure, use_container_width=True)

with lower_right:
    st.subheader("Customers by tenure group")
    if tenure_column is None:
        st.info("This chart needs a tenure column.")
    else:
        tenure_data = filtered_data.dropna(subset=[tenure_column]).copy()
        tenure_data["Tenure group"] = tenure_data[tenure_column].map(tenure_group)
        tenure_order = [
            "0–6 months",
            "7–12 months",
            "13–24 months",
            "25–48 months",
            "49+ months",
        ]
        tenure_summary = (
            tenure_data.groupby(["Tenure group", "_churn_status"])
            .size()
            .rename("Customers")
            .reset_index()
            .rename(columns={"_churn_status": "Customer status"})
        )
        tenure_summary["Tenure group"] = pd.Categorical(
            tenure_summary["Tenure group"],
            categories=tenure_order,
            ordered=True,
        )
        tenure_figure = px.bar(
            tenure_summary,
            x="Tenure group",
            y="Customers",
            color="Customer status",
            barmode="group",
            category_orders={"Tenure group": tenure_order},
            color_discrete_map=STATUS_COLORS,
            title="Customer segments by tenure and churn status",
        )
        tenure_figure.update_layout(
            xaxis_title="Tenure group (months)",
            yaxis_title="Customers",
        )
        st.plotly_chart(tenure_figure, use_container_width=True)

st.caption(
    "Tenure segments are defined as 0–6, 7–12, 13–24, 25–48 and 49+ months. "
    "The grouped chart compares actual eligible customer counts by churn status."
)

if tenure_column is not None:
    tenure_rate_summary = (
        tenure_data.groupby("Tenure group", observed=False)
        .agg(
            Eligible=("_churn_status", "size"),
            Churned=("_churn_status", lambda values: (values == "Churned").sum()),
        )
        .reset_index()
    )
    tenure_rate_summary["Churn rate (%)"] = (
        tenure_rate_summary["Churned"] / tenure_rate_summary["Eligible"] * 100
    )
    tenure_rate_summary["Category"] = tenure_rate_summary["Tenure group"].astype(str)
    tenure_rate_summary["Churn rate label"] = tenure_rate_summary.apply(
        lambda row: (
            f"{row['Churn rate (%)']:.1f}% "
            f"({row['Churned']:.0f}/{row['Eligible']:.0f})"
        ),
        axis=1,
    )
    tenure_rate_figure = px.bar(
        tenure_rate_summary,
        x="Category",
        y="Churn rate (%)",
        color_discrete_sequence=["#D97706"],
        text="Churn rate label",
        custom_data=["Eligible", "Churned"],
        category_orders={"Category": tenure_order},
        title="Churn rate by tenure group",
    )
    tenure_rate_figure.update_traces(
        hovertemplate=(
            "%{x}<br>Churn rate: %{y:.1f}%"
            "<br>Churned: %{customdata[1]:.0f}"
            "<br>Eligible customers: %{customdata[0]:.0f}<extra></extra>"
        )
    )
    tenure_rate_figure.update_layout(
        xaxis_title="Tenure group (months)",
        yaxis_title="Churn rate (%)",
        yaxis_range=[0, 100],
    )
    st.plotly_chart(tenure_rate_figure, use_container_width=True)

st.subheader("Monthly revenue at risk by contract type")
if contract_column is None or monthly_charges_column is None:
    st.info("This chart needs both contract type and monthly charges columns.")
else:
    risk_data = filtered_data.loc[
        (filtered_data["_churn_status"] == "Churned")
        & filtered_data[monthly_charges_column].notna()
    ]
    if risk_data.empty:
        st.info("No churned customers with usable monthly charges match these filters.")
    else:
        risk_summary = (
            risk_data.groupby(contract_column, dropna=False)
            .agg(
                monthly_charges_at_risk=(monthly_charges_column, "sum"),
                churned_customers=(customer_id_column or churn_column, "size"),
            )
            .reset_index()
            .rename(
                columns={
                    contract_column: "Contract type",
                    "monthly_charges_at_risk": "Monthly charges at risk",
                    "churned_customers": "Churned customers",
                }
            )
        )
        risk_figure = px.bar(
            risk_summary,
            x="Contract type",
            y="Monthly charges at risk",
            color_discrete_sequence=["#C2413B"],
            text_auto=".2f",
            custom_data=["Churned customers"],
            title="Sum of monthly charges for churned customers",
        )
        risk_figure.update_traces(
            hovertemplate=(
                "%{x}<br>Estimated monthly charges at risk: %{y:,.2f}"
                "<br>Churned customers with charges: %{customdata[0]:.0f}"
                "<extra></extra>"
            )
        )
        risk_figure.update_layout(
            xaxis_title="Contract type",
            yaxis_title="Monthly charges (currency not specified)",
        )
        st.plotly_chart(risk_figure, use_container_width=True)
        st.caption(
            "This is an estimate of recurring monthly charges associated with "
            "churn—not confirmed lost revenue. No currency is specified in the source."
        )

st.subheader("Monthly charges by customer status")
if monthly_charges_column is None:
    st.info("This analysis needs a monthly charges column.")
else:
    monthly_charge_data = filtered_data.dropna(subset=[monthly_charges_column])
    if monthly_charge_data.empty:
        st.info("No usable monthly charge values match the current filters.")
    else:
        monthly_charge_summary = (
            monthly_charge_data.groupby("_churn_status")
            .agg(
                customers=("_churn_status", "size"),
                average_monthly_charges=(monthly_charges_column, "mean"),
            )
            .reset_index()
            .rename(
                columns={
                    "_churn_status": "Customer status",
                    "customers": "Customers",
                    "average_monthly_charges": "Average monthly charges",
                }
            )
        )
        charge_figure = px.bar(
            monthly_charge_summary,
            x="Customer status",
            y="Average monthly charges",
            color="Customer status",
            color_discrete_map=STATUS_COLORS,
            text_auto=".2f",
            custom_data=["Customers"],
            title="Average monthly charges by churn status",
        )
        charge_figure.update_traces(
            hovertemplate=(
                "%{x}<br>Average monthly charges: %{y:,.2f}"
                "<br>Customers with valid charges: %{customdata[0]:.0f}"
                "<extra></extra>"
            )
        )
        charge_figure.update_layout(
            showlegend=False,
            xaxis_title="",
            yaxis_title="Average monthly charges (currency unspecified)",
        )
        st.plotly_chart(charge_figure, use_container_width=True)
        st.caption(
            "This compares average recurring charges by churn status; it does not "
            "represent lifetime value or confirmed revenue loss."
        )

st.subheader("Key Business Insights")
insight_messages: list[str] = []
if not filtered_data.empty:
    if contract_column is not None:
        if not contract_summary.empty:
            contract_insight_summary = contract_summary.rename(
                columns={"Contract type": "Category"}
            )
            insight_messages.append(
                category_insight(contract_insight_summary, "contract type")
            )
    if payment_column is not None:
        if not payment_summary.empty:
            insight_messages.append(
                category_insight(
                    payment_summary.rename(columns={"Payment method": "Category"}),
                    "payment method",
                )
            )
    if tenure_column is not None and not tenure_rate_summary.empty:
        insight_messages.append(
            category_insight(tenure_rate_summary, "tenure group")
        )
    if average_tenure is not None and pd.notna(average_tenure):
        insight_messages.append(
            f"Average tenure in this selection is **{average_tenure:.1f} months**."
        )
    if monthly_revenue_at_risk is not None and pd.notna(monthly_revenue_at_risk):
        insight_messages.append(
            f"Estimated monthly charges associated with churn are "
            f"**{format_number(monthly_revenue_at_risk)} unspecified charge units "
            "per month**. This is an estimate, not confirmed lost revenue."
        )
    if tenure_column is not None and not tenure_rate_summary.empty:
        retention_segments = tenure_rate_summary.loc[
            (tenure_rate_summary["Eligible"] >= MIN_INSIGHT_SAMPLE_SIZE)
            & (tenure_rate_summary["Churn rate (%)"] > (churn_rate or 0))
        ]
        if retention_segments.empty:
            insight_messages.append(
                "No tenure segment with at least "
                f"{MIN_INSIGHT_SAMPLE_SIZE} eligible customers has churn above the "
                "overall filtered rate; smaller segments are too limited to flag."
            )
        else:
            segment_descriptions = ", ".join(
                f"**{row['Category']}** ({row['Churn rate (%)']:.1f}%, "
                f"{row['Churned']:.0f}/{row['Eligible']:.0f})"
                for _, row in retention_segments.iterrows()
            )
            insight_messages.append(
                "Tenure segments above the overall churn rate and meeting the "
                f"minimum sample size may merit retention attention: {segment_descriptions}."
            )
if insight_messages:
    for message in insight_messages:
        st.markdown(f"- {message}")
else:
    st.info("No insights can be calculated for the current selection.")

st.subheader("Filtered customer data")
customer_count_label = (
    f"{customer_count:,} unique customers"
    if customer_count is not None
    else f"{len(filtered_data):,} eligible records; customer IDs unavailable"
)
st.caption(
    f"Current selection: **{customer_count_label}** across "
    f"{len(filtered_data):,} eligible records."
)
preview_columns = list(
    dict.fromkeys(
        column
        for column in (
            customer_id_column,
            tenure_column,
            contract_column,
            payment_column,
            monthly_charges_column,
            total_charges_column,
            churn_column,
        )
        if column is not None
    )
)
if preview_columns:
    export_data = filtered_data.loc[:, preview_columns].copy()
    with st.expander("Preview and download filtered customer records"):
        st.dataframe(
            export_data.head(100),
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "Download all filtered records as CSV",
            data=export_data.to_csv(index=False).encode("utf-8"),
            file_name="filtered_customer_churn.csv",
            mime="text/csv",
            disabled=export_data.empty,
        )
        if len(export_data) > 100:
            st.caption(
                "The preview shows the first 100 records; the CSV download contains "
                "all records matching the filters."
            )

with st.expander("Data quality, KPI definitions & limitations"):
    source_customer_count = (
        int(source_data[customer_id_column].nunique())
        if customer_id_column is not None
        else None
    )
    quality_metrics = st.columns(4)
    quality_metrics[0].metric("Source records", f"{len(source_data):,}")
    quality_metrics[1].metric(
        "Unique customer IDs",
        f"{source_customer_count:,}" if source_customer_count is not None else "N/A",
    )
    quality_metrics[2].metric("Exact duplicate rows", f"{exact_duplicate_count:,}")
    quality_metrics[3].metric(
        "Duplicate ID rows removed", f"{duplicate_customer_rows:,}"
    )
    st.write(
        f"**Source:** [EdVyro customer churn sample CSV]"
        "(https://edvyro.in/datasets/customer_churn_sample.csv). "
        "The local file was checked against the supplied dataset: both contain "
        f"{len(source_data):,} records and {len(source_columns)} columns."
    )
    st.write(
        "**Fields detected:** "
        f"customer ID `{customer_id_column}`, churn `{churn_column}`, "
        f"tenure `{tenure_column}`, contract `{contract_column}`, payment "
        f"`{payment_column}`, monthly charges `{monthly_charges_column}`, "
        f"total charges `{total_charges_column}`."
    )

    important_columns = list(
        dict.fromkeys(
            column
            for column in (
                customer_id_column,
                churn_column,
                tenure_column,
                contract_column,
                payment_column,
                monthly_charges_column,
                total_charges_column,
            )
            if column is not None
        )
    )
    quality_rows = []
    for column in important_columns:
        missing_count = int(cleaned_source_missing_counts.get(column, 0))
        invalid_count = int(numeric_invalid_counts.get(column, 0))
        if column == churn_column:
            invalid_count = missing_churn_count + len(
                data.loc[data["_churn_status"].isna() & data[churn_column].notna()]
            )
        quality_rows.append(
            {
                "Important field": str(column),
                "Missing / invalid": max(missing_count, invalid_count),
            }
        )
    if quality_rows:
        st.dataframe(
            pd.DataFrame(quality_rows),
            use_container_width=True,
            hide_index=True,
        )

    st.markdown(
        f"""
        **KPI definitions**
        - Churn rate = churned eligible customers ÷ all eligible customers × 100.
        - Retention rate = retained eligible customers ÷ the same eligible customers × 100.
        - Revenue at risk = monthly charges for churned customers; an estimate of
          recurring charges associated with churn, **not confirmed financial loss**.
        - Average tenure = mean valid tenure in months among eligible customers.

        **Data rules and limitations**
        - Eligible means a customer has a recognized churn value. Missing or
          unrecognized churn labels are excluded from both churn and retention rates.
          Missing labels: {missing_churn_count}; unrecognized labels:
          {len(unknown_churn_labels)} distinct value(s).
        - Exact duplicate rows are removed first. If customer IDs repeat after that,
          the first remaining row is kept. Rows without an ID are excluded from
          customer-level calculations.
        - Invalid numeric values and negative tenure/charge values are treated as
          missing, not replaced with invented values.
        - Highest-rate insights require at least {MIN_INSIGHT_SAMPLE_SIZE} eligible
          customers in a category and are descriptive only. This sample is small;
          do not interpret differences as statistically proven or causal.
        - Currency is not provided. Total charges are cumulative and are not used as
          recurring monthly revenue at risk.
        """
    )
