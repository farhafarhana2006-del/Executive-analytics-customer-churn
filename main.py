from __future__ import annotations

import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = Path(os.getenv(
    "CUSTOMER_CHURN_CSV",
    PROJECT_ROOT / "customer_churn.csv"
))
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
CHURN_COLORS = {"Retained": "#168C79", "Churned": "#D55C6B"}


def normalized_name(name: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).casefold())


def find_column(columns: list[object], candidates: tuple[str, ...]) -> object | None:
    candidate_names = {normalized_name(candidate) for candidate in candidates}
    return next(
        (column for column in columns if normalized_name(column) in candidate_names),
        None,
    )


def public_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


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


class DashboardData:
    def __init__(self, file_path: Path) -> None:
        self.file_path = file_path
        self.source_data = self._read_csv()
        self.source_columns = list(self.source_data.columns)
        self.columns = {
            "customer_id": find_column(
                self.source_columns,
                ("CustomerID", "CustomerId", "Customer ID", "ClientID"),
            ),
            "churn": find_column(
                self.source_columns, ("Churn", "ChurnStatus", "Churn Status")
            ),
            "tenure": find_column(
                self.source_columns,
                ("TenureMonths", "Tenure", "CustomerTenure", "MonthsTenure"),
            ),
            "contract": find_column(
                self.source_columns, ("ContractType", "Contract", "Contract Type")
            ),
            "payment": find_column(
                self.source_columns,
                ("PaymentMethod", "Payment", "Payment Method"),
            ),
            "gender": find_column(
                self.source_columns,
                ("Gender", "Sex"),
            ),
            "senior_citizen": find_column(
                self.source_columns,
                ("SeniorCitizen", "Senior Citizen"),
            ),
            "internet_service": find_column(
                self.source_columns,
                ("InternetService", "Internet Service"),
            ),
            "monthly_charges": find_column(
                self.source_columns,
                ("MonthlyCharges", "MonthlyCharge", "Monthly Revenue"),
            ),
            "total_charges": find_column(
                self.source_columns, ("TotalCharges", "TotalCharge", "Total Revenue")
            ),
        }
        if self.columns["churn"] is None:
            raise ValueError(
                "The CSV needs a churn-status column such as Churn or ChurnStatus. "
                f"Columns found: {', '.join(map(str, self.source_columns))}"
            )
        self.data, self.quality = self._clean_data()

    def _read_csv(self) -> pd.DataFrame:
        if not self.file_path.is_file():
            raise FileNotFoundError(
                f"Customer dataset not found at {self.file_path}. "
                "Place customer_churn_sample.csv in the project root."
            )
        try:
            frame = pd.read_csv(self.file_path)
        except (UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
            raise ValueError(f"Could not read the customer CSV: {exc}") from exc
        if frame.empty:
            raise ValueError("The customer CSV has a header but contains no records.")
        return frame

    def _clean_data(self) -> tuple[pd.DataFrame, dict[str, Any]]:
        data = self.source_data.copy()
        for column in data.select_dtypes(include=["object", "string"]).columns:
            data[column] = data[column].map(
                lambda value: value.strip() if isinstance(value, str) else value
            ).replace("", pd.NA)

        missing_by_column = data.isna().sum()
        exact_duplicates = int(data.duplicated().sum())

        customer_column = self.columns["customer_id"]
        missing_customer_ids = 0
        duplicate_customer_ids = 0
        if customer_column is not None:
            data = data.drop_duplicates().copy()
            missing_customer_ids = int(data[customer_column].isna().sum())
            data = data.loc[data[customer_column].notna()].copy()
            duplicate_customer_ids = int(data.duplicated(subset=[customer_column]).sum())
            data = data.drop_duplicates(subset=[customer_column], keep="first").copy()

        invalid_numeric: dict[str, int] = {}
        for key in ("tenure", "monthly_charges", "total_charges"):
            column = self.columns[key]
            if column is None:
                continue
            data[column] = pd.to_numeric(data[column], errors="coerce")
            data.loc[data[column] < 0, column] = pd.NA
            invalid_numeric[str(column)] = int(data[column].isna().sum())

        churn_column = self.columns["churn"]
        normalized_churn = (
            data[churn_column].astype("string").str.casefold().str.strip()
        )
        data["_churn_status"] = normalized_churn.map(CHURN_LABELS)
        missing_churn = int(data[churn_column].isna().sum())
        unknown_labels = sorted(
            data.loc[data["_churn_status"].isna(), churn_column]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )
        eligible_data = data.loc[data["_churn_status"].notna()].copy()
        quality = {
            "source": "https://edvyro.in/datasets/customer_churn_sample.csv",
            "source_records": len(self.source_data),
            "source_columns": len(self.source_columns),
            "source_column_names": [str(column) for column in self.source_columns],
            "loaded_records": len(data),
            "eligible_records": len(eligible_data),
            "unique_customers": (
                int(data[customer_column].nunique())
                if customer_column is not None
                else None
            ),
            "missing_values_by_column": {
                str(column): int(count)
                for column, count in missing_by_column.items()
                if count > 0
            },
            "important_missing_values": {
                str(self.columns[key]): int(missing_by_column.get(self.columns[key], 0))
                for key in (
                    "customer_id",
                    "churn",
                    "tenure",
                    "contract",
                    "payment",
                    "monthly_charges",
                    "total_charges",
                )
                if self.columns[key] is not None
            },
            "exact_duplicate_rows_detected": exact_duplicates,
            "exact_duplicate_rows_removed": (
                exact_duplicates if customer_column is not None else 0
            ),
            "duplicate_customer_id_rows_removed": duplicate_customer_ids,
            "rows_missing_customer_id_removed": missing_customer_ids,
            "missing_churn_labels": missing_churn,
            "unrecognized_churn_labels": unknown_labels,
            "invalid_numeric_values_by_column": invalid_numeric,
            "churn_label_counts": {
                "(Missing)" if pd.isna(label) else str(label): int(count)
                for label, count in self.source_data[churn_column]
                .value_counts(dropna=False)
                .items()
            },
            "recognized_churn_mapping": {
                "Churned": ["Yes", "Churn", "Churned", "True", "1", "Left", "Cancelled"],
                "Retained": ["No", "Retained", "Active", "False", "0", "Stay"],
            },
            "assumptions": [
                "Exact duplicate records are retained when no stable customer ID column exists.",
                "For repeated customer IDs, the first remaining record is retained.",
                "Rows with missing IDs are excluded from customer-level calculations.",
                "Missing or unrecognized churn labels are excluded from the eligible population.",
                "Negative tenure and charge values are treated as missing.",
                "Currency is not specified by the source dataset.",
            ],
            "last_refreshed": datetime.fromtimestamp(
                self.file_path.stat().st_mtime, timezone.utc
            ).isoformat(),
        }
        return eligible_data, quality

    def apply_filters(
        self,
        contracts: list[str] | None,
        filter_contract: bool,
        payment_methods: list[str] | None,
        filter_payment: bool,
        tenure_min: float | None,
        tenure_max: float | None,
    ) -> pd.DataFrame:
        if tenure_min is not None and tenure_max is not None and tenure_min > tenure_max:
            raise HTTPException(
                status_code=422, detail="tenure_min cannot exceed tenure_max."
            )
        result = self.data.copy()

        contract_column = self.columns["contract"]
        if filter_contract and contract_column is None:
            raise HTTPException(
                status_code=422,
                detail="Contract filtering is unavailable because no contract column was found.",
            )
        if filter_contract:
            allowed = set(contracts or [])
            known = set(result[contract_column].dropna().astype(str).unique())
            invalid = allowed - known
            if invalid:
                raise HTTPException(
                    status_code=422,
                    detail=f"Unknown contract type(s): {', '.join(sorted(invalid))}",
                )
            result = result.loc[result[contract_column].astype("string").isin(allowed)]

        payment_column = self.columns["payment"]
        if filter_payment and payment_column is None:
            raise HTTPException(
                status_code=422,
                detail="Payment filtering is unavailable because no payment-method column was found.",
            )
        if filter_payment:
            allowed = set(payment_methods or [])
            known = set(result[payment_column].dropna().astype(str).unique())
            invalid = allowed - known
            if invalid:
                raise HTTPException(
                    status_code=422,
                    detail=f"Unknown payment method(s): {', '.join(sorted(invalid))}",
                )
            result = result.loc[result[payment_column].astype("string").isin(allowed)]

        tenure_column = self.columns["tenure"]
        if tenure_column is None and (
            tenure_min is not None or tenure_max is not None
        ):
            raise HTTPException(
                status_code=422,
                detail="Tenure filtering is unavailable because no tenure column was found.",
            )
        if tenure_column is not None and (
            tenure_min is not None or tenure_max is not None
        ):
            minimum = (
                tenure_min
                if tenure_min is not None
                else float(self.data[tenure_column].min())
            )
            maximum = (
                tenure_max
                if tenure_max is not None
                else float(self.data[tenure_column].max())
            )
            full_range = (
                minimum <= float(self.data[tenure_column].min())
                and maximum >= float(self.data[tenure_column].max())
            )
            matches = result[tenure_column].between(minimum, maximum)
            if full_range:
                matches = matches | result[tenure_column].isna()
            result = result.loc[matches]
        return result

    def filter_options(self) -> dict[str, Any]:
        contract = self.columns["contract"]
        payment = self.columns["payment"]
        tenure = self.columns["tenure"]
        tenure_values = (
            self.data[tenure].dropna() if tenure is not None else pd.Series(dtype=float)
        )
        return {
            "contracts": (
                sorted(self.data[contract].dropna().astype(str).unique().tolist())
                if contract is not None
                else []
            ),
            "payment_methods": (
                sorted(self.data[payment].dropna().astype(str).unique().tolist())
                if payment is not None
                else []
            ),
            "tenure": (
                {
                    "min": float(tenure_values.min()),
                    "max": float(tenure_values.max()),
                }
                if not tenure_values.empty
                else None
            ),
        }

    def customer_view(self, data: pd.DataFrame) -> pd.DataFrame:
        available = [
            self.columns[key]
            for key in (
                "customer_id",
                "tenure",
                "contract",
                "payment",
                "monthly_charges",
                "total_charges",
                "churn",
            )
            if self.columns[key] is not None
        ]
        view = data.loc[:, available].copy()
        if self.columns["churn"] is not None:
            view["Churn status"] = data["_churn_status"]
        return view


try:
    dashboard_data = DashboardData(DATA_FILE)
except (FileNotFoundError, ValueError) as startup_error:
    dashboard_data = None
    startup_error_message = str(startup_error)
else:
    startup_error_message = ""

app = FastAPI(
    title="EdVyro Customer Churn Dashboard API",
    version="1.0.0",
    description="Filtered customer churn, retention and recurring charge analytics.",
)

configured_origins = os.getenv("CORS_ORIGINS", "").strip()
allowed_origins = [
    origin.strip()
    for origin in (
        configured_origins.split(",")
        if configured_origins
        else [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:5174",
            "http://127.0.0.1:5174",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
        ]
    )
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET"],
    allow_headers=["*"],
)


def get_dataset() -> DashboardData:
    if dashboard_data is None:
        raise HTTPException(status_code=503, detail=startup_error_message)
    return dashboard_data


def filtered_frame(
    contracts: list[str] | None,
    filter_contract: bool,
    payment_methods: list[str] | None,
    filter_payment: bool,
    tenure_min: float | None,
    tenure_max: float | None,
) -> tuple[DashboardData, pd.DataFrame]:
    dataset = get_dataset()
    return dataset, dataset.apply_filters(
        contracts,
        filter_contract,
        payment_methods,
        filter_payment,
        tenure_min,
        tenure_max,
    )


def churn_rate_percentage(churned: int, eligible: int) -> float | None:
    return churned / eligible * 100 if eligible > 0 else None


def group_churn(data: pd.DataFrame, column: object | None) -> list[dict[str, Any]]:
    if column is None:
        return []
    grouped = (
        data.groupby(column, dropna=False)
        .agg(
            eligible=(
                "_churn_status",
                lambda values: values.isin(("Churned", "Retained")).sum(),
            ),
            churned=("_churn_status", lambda values: (values == "Churned").sum()),
            retained=("_churn_status", lambda values: (values == "Retained").sum()),
        )
        .reset_index()
    )
    rows = []
    for _, row in grouped.iterrows():
        eligible = int(row["eligible"])
        rows.append(
            {
                "category": "(Missing)" if pd.isna(row[column]) else str(row[column]),
                "eligible": eligible,
                "churned": int(row["churned"]),
                "retained": int(row["retained"]),
                "churn_rate": churn_rate_percentage(int(row["churned"]), eligible),
            }
        )
    return rows


def build_insight(summary: list[dict[str, Any]], dimension: str) -> dict[str, Any]:
    comparable = []
    for item in summary:
        churned = int(item["churned"])
        retained = int(item["retained"])
        eligible = churned + retained
        if eligible >= MIN_INSIGHT_SAMPLE_SIZE:
            comparable.append(
                {
                    **item,
                    "eligible": eligible,
                    "churned": churned,
                    "retained": retained,
                    "churn_rate": churn_rate_percentage(churned, eligible),
                }
            )
    if not comparable:
        return {
            "dimension": dimension,
            "category": None,
            "rate": None,
            "eligible": None,
            "churned": None,
            "message": (
                f"No {dimension.lower()} category has at least "
                f"{MIN_INSIGHT_SAMPLE_SIZE} eligible customers; a highest-rate "
                "conclusion would be unreliable."
            ),
        }
    highest_rate = max(item["churn_rate"] for item in comparable)
    leaders = [item for item in comparable if item["churn_rate"] == highest_rate]
    eligible = sum(item["eligible"] for item in leaders)
    churned = sum(item["churned"] for item in leaders)
    return {
        "dimension": dimension,
        "category": ", ".join(item["category"] for item in leaders),
        "rate": churn_rate_percentage(churned, eligible),
        "eligible": eligible,
        "churned": churned,
        "message": "Highest observed rate among categories meeting the minimum sample; descriptive, not causal.",
    }


def make_insights(
    data: pd.DataFrame, dataset: DashboardData, kpis: dict[str, Any]
) -> list[dict[str, Any]]:
    contract_summary = group_churn(data, dataset.columns["contract"])
    payment_summary = group_churn(data, dataset.columns["payment"])
    tenure_column = dataset.columns["tenure"]
    tenure_summary: list[dict[str, Any]] = []
    if tenure_column is not None:
        tenure_data = data.dropna(subset=[tenure_column]).copy()
        tenure_data["_tenure_group"] = tenure_data[tenure_column].map(tenure_group)
        tenure_summary = group_churn(tenure_data, "_tenure_group")

    insights = [
        build_insight(contract_summary, "Contract type"),
        build_insight(payment_summary, "Payment method"),
        build_insight(tenure_summary, "Tenure group"),
    ]
    if kpis["revenue_at_risk"] is not None:
        insights.append(
            {
                "dimension": "Revenue at risk",
                "category": None,
                "rate": None,
                "eligible": kpis["churned_customers"],
                "churned": kpis["churned_customers"],
                "value": kpis["revenue_at_risk"],
                "message": (
                    "Estimated recurring monthly charges associated with churn; "
                    "not confirmed financial loss and currency is unspecified."
                ),
            }
        )
    if kpis["churn_rate"] is not None and tenure_summary:
        attention = [
            item
            for item in tenure_summary
            if item["eligible"] >= MIN_INSIGHT_SAMPLE_SIZE
            and item["churn_rate"] > kpis["churn_rate"]
        ]
        insights.append(
            {
                "dimension": "Retention attention",
                "category": ", ".join(item["category"] for item in attention) or None,
                "rate": churn_rate_percentage(
                    sum(item["churned"] for item in attention),
                    sum(item["eligible"] for item in attention),
                ),
                "eligible": sum(item["eligible"] for item in attention),
                "churned": sum(item["churned"] for item in attention),
                "message": (
                    "Tenure groups above the filtered churn rate and with at least "
                    f"{MIN_INSIGHT_SAMPLE_SIZE} eligible customers may warrant review. "
                    "This is a screening signal, not evidence of cause."
                    if attention
                    else "No tenure group meeting the sample threshold exceeds the overall filtered churn rate."
                ),
            }
        )
    return insights


def calculate_kpis(data: pd.DataFrame, dataset: DashboardData) -> dict[str, Any]:
    churned = int((data["_churn_status"] == "Churned").sum())
    retained = int((data["_churn_status"] == "Retained").sum())
    eligible = churned + retained
    customer_column = dataset.columns["customer_id"]
    customer_count = (
        int(data[customer_column].nunique())
        if customer_column is not None
        else eligible
    )
    monthly_column = dataset.columns["monthly_charges"]
    if monthly_column is None:
        revenue_at_risk = None
        monthly_revenue = None
    else:
        revenue_value = data.loc[
            data["_churn_status"] == "Churned", monthly_column
        ].sum(min_count=1)
        revenue_at_risk = (
            float(revenue_value) if pd.notna(revenue_value) else None
        )
        monthly_revenue_value = data[monthly_column].sum(min_count=1)
        monthly_revenue = (
            float(monthly_revenue_value)
            if pd.notna(monthly_revenue_value)
            else None
        )
    tenure_column = dataset.columns["tenure"]
    average_tenure = (
        float(data[tenure_column].mean())
        if tenure_column is not None and data[tenure_column].notna().any()
        else None
    )
    customer_rates_available = eligible > 0
    return {
        "total_customers": customer_count,
        "eligible_customers": eligible,
        "churned_customers": churned,
        "retained_customers": retained,
        "churn_rate": (
            churned / eligible * 100
            if eligible and customer_rates_available
            else None
        ),
        "retention_rate": (
            retained / eligible * 100
            if eligible and customer_rates_available
            else None
        ),
        "monthly_revenue": monthly_revenue,
        "revenue_at_risk": revenue_at_risk,
        "average_tenure_months": average_tenure,
        "currency": None,
        "currency_label": "Unspecified charge units",
        "revenue_at_risk_is_estimate": True,
    }


def filtered_endpoint_data(
    contracts: list[str] | None = None,
    filter_contract: bool = False,
    payment_methods: list[str] | None = None,
    filter_payment: bool = False,
    tenure_min: float | None = None,
    tenure_max: float | None = None,
) -> tuple[DashboardData, pd.DataFrame]:
    return filtered_frame(
        contracts,
        filter_contract,
        payment_methods,
        filter_payment,
        tenure_min,
        tenure_max,
    )


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok" if dashboard_data is not None else "error",
        "dataset_available": dashboard_data is not None,
        "message": startup_error_message or "API and customer dataset are ready.",
    }


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/metadata")
def metadata() -> dict[str, Any]:
    dataset = get_dataset()
    return {
        "columns": {key: str(value) if value is not None else None for key, value in dataset.columns.items()},
        "source": dataset.quality["source"],
        "last_refreshed": dataset.quality["last_refreshed"],
        "filters": dataset.filter_options(),
        "quality": dataset.quality,
        "minimum_insight_sample_size": MIN_INSIGHT_SAMPLE_SIZE,
    }


@app.get("/api/kpis")
def kpis(
    contracts: list[str] | None = Query(default=None),
    filter_contract: bool = False,
    payment_methods: list[str] | None = Query(default=None),
    filter_payment: bool = False,
    tenure_min: float | None = None,
    tenure_max: float | None = None,
) -> dict[str, Any]:
    dataset, data = filtered_endpoint_data(
        contracts, filter_contract, payment_methods, filter_payment, tenure_min, tenure_max
    )
    values = calculate_kpis(data, dataset)
    values["insights"] = make_insights(data, dataset, values)
    return values


@app.get("/api/executive-summary")
def executive_summary(
    contracts: list[str] | None = Query(default=None),
    filter_contract: bool = False,
    payment_methods: list[str] | None = Query(default=None),
    filter_payment: bool = False,
    tenure_min: float | None = None,
    tenure_max: float | None = None,
) -> dict[str, Any]:
    dataset, data = filtered_endpoint_data(
        contracts, filter_contract, payment_methods, filter_payment, tenure_min, tenure_max
    )
    kpis = calculate_kpis(data, dataset)
    churn_analysis = {
        "contract": group_churn(data, dataset.columns["contract"]),
        "payment": group_churn(data, dataset.columns["payment"]),
    }

    tenure_column = dataset.columns["tenure"]
    tenure_analysis: list[dict[str, Any]] = []
    if tenure_column is not None:
        tenure_data = data.dropna(subset=[tenure_column]).copy()
        tenure_data["_tenure_group"] = tenure_data[tenure_column].map(tenure_group)
        tenure_analysis = group_churn(tenure_data, "_tenure_group")

    def highest(segments: list[dict[str, Any]], dimension: str) -> dict[str, Any] | None:
        eligible = [item for item in segments if item["eligible"] >= MIN_INSIGHT_SAMPLE_SIZE]
        if not eligible:
            return None
        highest_rate = max(item["churn_rate"] for item in eligible)
        leaders = [item for item in eligible if item["churn_rate"] == highest_rate]
        return {
            "dimension": dimension,
            "category": ", ".join(item["category"] for item in leaders),
            "rate": highest_rate,
            "eligible": sum(item["eligible"] for item in leaders),
            "churned": sum(item["churned"] for item in leaders),
        }

    contract_finding = highest(churn_analysis["contract"], "Contract type")
    payment_finding = highest(churn_analysis["payment"], "Payment method")
    tenure_finding = highest(tenure_analysis, "Early tenure")

    insights = [
        {
            "number": 1,
            "title": "Overall customer churn",
            "value": kpis["churn_rate"],
            "value_label": f'{kpis["churn_rate"]:.1f}%' if kpis["churn_rate"] is not None else "Unavailable",
            "evidence": f'{kpis["churned_customers"]:,} of {kpis["eligible_customers"]:,} eligible records are labeled churned.',
            "meaning": "Churn is a material baseline issue for retention planning.",
            "business_impact": "Provides the primary KPI for measuring whether retention work is reducing customer loss.",
            "action": "Set a monthly churn baseline and test interventions against a holdout group.",
            "caution": "This is an observed cross-sectional rate, not a forecast or a causal estimate.",
        },
        {
            "number": 2,
            "title": "Contract type",
            "value": contract_finding["rate"] if contract_finding else None,
            "value_label": f'{contract_finding["rate"]:.1f}% churn' if contract_finding else "Unavailable",
            "evidence": (
                f'{contract_finding["category"]}: {contract_finding["churned"]:,} churned of '
                f'{contract_finding["eligible"]:,} eligible records.'
                if contract_finding else "No contract segment meets the minimum comparison sample."
            ),
            "meaning": "Flexible contract commitments are associated with the highest observed churn.",
            "business_impact": "Contract renewal campaigns can concentrate effort on a large, identifiable segment.",
            "action": "Pilot targeted renewal reminders and value offers for month-to-month customers.",
            "caution": "Contract length is associated with churn; it does not prove that changing terms caused it.",
        },
        {
            "number": 3,
            "title": "Payment method",
            "value": payment_finding["rate"] if payment_finding else None,
            "value_label": f'{payment_finding["rate"]:.1f}% churn' if payment_finding else "Unavailable",
            "evidence": (
                f'{payment_finding["category"]}: {payment_finding["churned"]:,} churned of '
                f'{payment_finding["eligible"]:,} eligible records.'
                if payment_finding else "No payment segment meets the minimum comparison sample."
            ),
            "meaning": "One payment method is associated with more customer loss than the compared methods.",
            "business_impact": "Payment friction may be an actionable operational issue, especially if it is concentrated in checkout or billing.",
            "action": "Review failed-payment journeys and test clearer reminders or simpler payment updates.",
            "caution": "Payment method may reflect different customer groups or plan choices.",
        },
        {
            "number": 4,
            "title": "Early customer tenure",
            "value": tenure_finding["rate"] if tenure_finding else None,
            "value_label": f'{tenure_finding["category"]}: {tenure_finding["rate"]:.1f}% churn' if tenure_finding else "Unavailable",
            "evidence": (
                f'{tenure_finding["churned"]:,} churned of {tenure_finding["eligible"]:,} eligible records '
                f'in the highest comparable tenure segment.'
                if tenure_finding else "No tenure segment meets the minimum comparison sample."
            ),
            "meaning": "The highest-risk tenure period occurs early in the customer relationship.",
            "business_impact": "Proactive onboarding can address churn when customers are still establishing value.",
            "action": "Increase check-ins, setup help and value communication during the first six months.",
            "caution": "Tenure is descriptive; the data has no activation, complaint or cancellation timeline.",
        },
        {
            "number": 5,
            "title": "Recurring charge exposure",
            "value": kpis["revenue_at_risk"],
            "value_label": (
                f'{kpis["revenue_at_risk"]:,.2f} charge units / month'
                if kpis["revenue_at_risk"] is not None else "Unavailable"
            ),
            "evidence": (
                f"Monthly charges sum to {kpis['revenue_at_risk']:,.2f} charge units for "
                f"{kpis['churned_customers']:,} churned records."
                if kpis["revenue_at_risk"] is not None else "Monthly charge data is unavailable."
            ),
            "meaning": "Churn is associated with a substantial amount of recurring monthly charge exposure.",
            "business_impact": "Exposure helps prioritize retention work but is not a confirmed financial loss.",
            "action": "Prioritize segments by both churn rate and charge exposure, then measure incremental value from pilots.",
            "caution": "No currency is specified. This is not profit, lifetime value or guaranteed recovered revenue.",
        },
    ]

    baseline_churned = kpis["churned_customers"]
    baseline_exposure = kpis["revenue_at_risk"]
    scenarios = []
    for name, reduction in (
        ("Conservative", 0.05),
        ("Moderate", 0.10),
        ("Optimistic", 0.15),
    ):
        retained = round(baseline_churned * reduction)
        protected = baseline_exposure * reduction if baseline_exposure is not None else None
        remaining = baseline_churned - retained
        eligible = kpis["eligible_customers"]
        scenarios.append({
            "scenario": name,
            "assumed_reduction": reduction,
            "assumed_reduction_label": f"{reduction:.0%}",
            "estimated_customers_retained": retained,
            "estimated_charge_units_protected": protected,
            "estimated_remaining_churned": remaining,
            "estimated_churn_rate": remaining / eligible * 100 if eligible else None,
        })

    recommendations = [
        {
            "number": 1,
            "action": "Pilot contract renewal and value communication",
            "segment": contract_finding["category"] if contract_finding else "Flexible-contract customers",
            "reason": "The highest-risk contract segment is directly identifiable and suitable for a controlled campaign.",
            "priority": "High",
            "kpi": "Churn rate and incremental retained customers",
        },
        {
            "number": 2,
            "action": "Strengthen early-customer onboarding",
            "segment": "Customers in their first six months",
            "reason": "Early-tenure churn is elevated and onboarding is controllable by the business.",
            "priority": "High",
            "kpi": "Tenure-band churn rate",
        },
        {
            "number": 3,
            "action": "Investigate electronic-check payment friction",
            "segment": payment_finding["category"] if payment_finding else "Electronic-check customers",
            "reason": "A payment-method pattern may indicate billing or payment-process issues worth diagnosing.",
            "priority": "High",
            "kpi": "Payment-method churn and failed-payment resolution",
        },
        {
            "number": 4,
            "action": "Improve service support and plan-value communication",
            "segment": "High-charge, higher-risk plan customers",
            "reason": "Combining service experience and charge exposure can reveal where intervention may protect the most recurring charges.",
            "priority": "Medium",
            "kpi": "Segment churn and complaint resolution",
        },
        {
            "number": 5,
            "action": "Run randomized holdout experiments",
            "segment": "Matched customers in proposed retention campaigns",
            "reason": "The analysis identifies associations, so a controlled test is needed before scaling or claiming impact.",
            "priority": "Medium",
            "kpi": "Incremental retention versus holdout",
        },
    ]

    return {
        "baseline": {
            "eligible_customers": kpis["eligible_customers"],
            "churned_customers": baseline_churned,
            "retained_customers": kpis["retained_customers"],
            "churn_rate": kpis["churn_rate"],
            "retention_rate": kpis["retention_rate"],
            "monthly_revenue": kpis["monthly_revenue"],
            "revenue_at_risk": baseline_exposure,
            "currency_label": kpis["currency_label"],
        },
        "insights": insights,
        "recommendations": recommendations,
        "scenarios": scenarios,
        "scenario_methodology": (
            "Hypothetical calculation: estimated records retained = observed churned records "
            "× assumed reduction; protected charge units = observed monthly charge exposure "
            "× assumed reduction. These are scenario illustrations, not forecasts."
        ),
        "limitations": [
            "The data is cross-sectional and does not establish causation.",
            "No currency, cancellation reasons, intervention costs, profit margins or follow-up dates are included.",
            "Revenue at risk is monthly charge exposure associated with churn, not confirmed loss or future revenue.",
            "Scenario results exclude offer cost, margin impact, attrition timing and sustained effects.",
        ],
    }


@app.get("/api/churn-analysis")
def churn_analysis(
    contracts: list[str] | None = Query(default=None),
    filter_contract: bool = False,
    payment_methods: list[str] | None = Query(default=None),
    filter_payment: bool = False,
    tenure_min: float | None = None,
    tenure_max: float | None = None,
) -> dict[str, Any]:
    dataset, data = filtered_endpoint_data(
        contracts, filter_contract, payment_methods, filter_payment, tenure_min, tenure_max
    )
    kpi_values = calculate_kpis(data, dataset)
    counts = [
        {
            "status": status,
            "count": count,
            "percentage": count / kpi_values["eligible_customers"] * 100
            if kpi_values["eligible_customers"]
            else 0,
            "color": CHURN_COLORS[status],
        }
        for status, count in (
            ("Retained", kpi_values["retained_customers"]),
            ("Churned", kpi_values["churned_customers"]),
        )
    ]
    contract_summary = group_churn(data, dataset.columns["contract"])
    payment_summary = group_churn(data, dataset.columns["payment"])
    return {
        "distribution": counts,
        "by_contract": contract_summary,
        "by_payment_method": payment_summary,
        "insights": [
            build_insight(contract_summary, "Contract type"),
            build_insight(payment_summary, "Payment method"),
        ],
    }


@app.get("/api/customer-segments")
def customer_segments(
    contracts: list[str] | None = Query(default=None),
    filter_contract: bool = False,
    payment_methods: list[str] | None = Query(default=None),
    filter_payment: bool = False,
    tenure_min: float | None = None,
    tenure_max: float | None = None,
) -> dict[str, Any]:
    dataset, data = filtered_endpoint_data(
        contracts, filter_contract, payment_methods, filter_payment, tenure_min, tenure_max
    )
    tenure_column = dataset.columns["tenure"]
    if tenure_column is None:
        return {"available": False, "reason": "No tenure field was found.", "by_tenure": [], "by_status": []}
    tenure_data = data.dropna(subset=[tenure_column]).copy()
    tenure_data["tenure_group"] = tenure_data[tenure_column].map(tenure_group)
    tenure_order = ["0–6 months", "7–12 months", "13–24 months", "25–48 months", "49+ months"]
    counts = (
        tenure_data.groupby(["tenure_group", "_churn_status"], observed=True)
        .size()
        .rename("customers")
        .reset_index()
    )
    by_tenure = []
    for group in tenure_order:
        group_counts = counts.loc[counts["tenure_group"] == group]
        churned = int(group_counts.loc[group_counts["_churn_status"] == "Churned", "customers"].sum())
        retained = int(group_counts.loc[group_counts["_churn_status"] == "Retained", "customers"].sum())
        eligible = churned + retained
        by_tenure.append(
            {
                "category": group,
                "tenure_group": group,
                "eligible": eligible,
                "churned": churned,
                "retained": retained,
                "churn_rate": churned / eligible * 100 if eligible else None,
            }
        )
    by_status = [
        {
            "status": status,
            "customers": int((data["_churn_status"] == status).sum()),
            "color": CHURN_COLORS[status],
        }
        for status in ("Retained", "Churned")
    ]
    return {
        "available": True,
        "definition": "Tenure bands: 0–6, 7–12, 13–24, 25–48, and 49+ months.",
        "by_tenure": by_tenure,
        "by_status": by_status,
        "insights": [build_insight(by_tenure, "Tenure group")],
    }


@app.get("/api/revenue-risk")
def revenue_risk(
    contracts: list[str] | None = Query(default=None),
    filter_contract: bool = False,
    payment_methods: list[str] | None = Query(default=None),
    filter_payment: bool = False,
    tenure_min: float | None = None,
    tenure_max: float | None = None,
) -> dict[str, Any]:
    dataset, data = filtered_endpoint_data(
        contracts, filter_contract, payment_methods, filter_payment, tenure_min, tenure_max
    )
    monthly_column = dataset.columns["monthly_charges"]
    contract_column = dataset.columns["contract"]
    if monthly_column is None:
        return {
            "available": False,
            "reason": "No monthly charges field was found.",
            "total": None,
            "by_contract": [],
            "average_by_status": [],
        }
    churned_data = data.loc[
        (data["_churn_status"] == "Churned") & data[monthly_column].notna()
    ]
    by_contract = []
    if contract_column is not None:
        for _, group in churned_data.groupby(contract_column, dropna=False):
            category = group[contract_column].iloc[0]
            by_contract.append(
                {
                    "contract": "(Missing)" if pd.isna(category) else str(category),
                    "monthly_charges_at_risk": float(group[monthly_column].sum()),
                    "churned_customers": int(len(group)),
                }
            )
        by_contract.sort(key=lambda row: row["monthly_charges_at_risk"], reverse=True)

    average_by_status = []
    valid_charges = data.dropna(subset=[monthly_column])
    for status in ("Retained", "Churned"):
        status_data = valid_charges.loc[valid_charges["_churn_status"] == status]
        average_by_status.append(
            {
                "status": status,
                "customers": int(len(status_data)),
                "average_monthly_charges": (
                    float(status_data[monthly_column].mean())
                    if not status_data.empty
                    else None
                ),
                "color": CHURN_COLORS[status],
            }
        )
    total = churned_data[monthly_column].sum(min_count=1)
    return {
        "available": True,
        "total": float(total) if pd.notna(total) else None,
        "currency": None,
        "currency_label": "Unspecified charge units",
        "is_estimate": True,
        "by_contract": by_contract,
        "average_by_status": average_by_status,
        "message": (
            "Estimated recurring monthly charges associated with churn, not confirmed "
            "financial loss. Currency is unspecified."
        ),
    }


@app.get("/api/customers")
def customers(
    contracts: list[str] | None = Query(default=None),
    filter_contract: bool = False,
    payment_methods: list[str] | None = Query(default=None),
    filter_payment: bool = False,
    tenure_min: float | None = None,
    tenure_max: float | None = None,
    search: str = "",
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=10, ge=1, le=100),
) -> dict[str, Any]:
    dataset, data = filtered_endpoint_data(
        contracts, filter_contract, payment_methods, filter_payment, tenure_min, tenure_max
    )
    view = dataset.customer_view(data)
    if search.strip():
        searchable = view.astype("string").fillna("")
        mask = searchable.apply(
            lambda column: column.str.contains(search.strip(), case=False, regex=False)
        ).any(axis=1)
        view = view.loc[mask]
    total = len(view)
    start = (page - 1) * page_size
    records = [
        {str(key): public_value(value) for key, value in row.items()}
        for row in view.iloc[start : start + page_size].to_dict(orient="records")
    ]
    return {
        "records": records,
        "columns": [str(column) for column in view.columns],
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": (total + page_size - 1) // page_size,
    }


@app.get("/api/customers/export")
def export_customers(
    contracts: list[str] | None = Query(default=None),
    filter_contract: bool = False,
    payment_methods: list[str] | None = Query(default=None),
    filter_payment: bool = False,
    tenure_min: float | None = None,
    tenure_max: float | None = None,
    search: str = "",
) -> StreamingResponse:
    dataset, data = filtered_endpoint_data(
        contracts, filter_contract, payment_methods, filter_payment, tenure_min, tenure_max
    )
    view = dataset.customer_view(data)
    if search.strip():
        searchable = view.astype("string").fillna("")
        mask = searchable.apply(
            lambda column: column.str.contains(search.strip(), case=False, regex=False)
        ).any(axis=1)
        view = view.loc[mask]
    csv_data = view.to_csv(index=False).encode("utf-8")
    return StreamingResponse(
        iter([csv_data]),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="filtered_customers.csv"'},
    )
