import unittest

import pandas as pd

from backend.main import (
    MIN_INSIGHT_SAMPLE_SIZE,
    build_insight,
    calculate_kpis,
    dashboard_data,
    group_churn,
    make_insights,
    tenure_group,
)


class ChurnInsightTests(unittest.TestCase):
    def test_group_rates_use_only_recognized_churn_statuses(self) -> None:
        data = pd.DataFrame(
            {
                "contract": ["One Year"] * 4,
                "_churn_status": ["Churned", "Retained", None, "Unknown"],
            }
        )

        result = group_churn(data, "contract")[0]

        self.assertEqual(result["eligible"], 2)
        self.assertEqual(result["churned"], 1)
        self.assertEqual(result["retained"], 1)
        self.assertEqual(result["churn_rate"], 50)

    def test_insight_rate_is_recomputed_from_displayed_counts(self) -> None:
        result = build_insight(
            [
                {
                    "category": "13–24 months",
                    "eligible": 5,
                    "churned": 2,
                    "retained": 3,
                    "churn_rate": 200,
                }
            ],
            "Tenure group",
        )

        self.assertEqual(result["rate"], 40)
        self.assertEqual(result["churned"], 2)
        self.assertEqual(result["eligible"], 5)

    def test_real_dataset_rates_and_tenure_insight_are_consistent(self) -> None:
        self.assertIsNotNone(dashboard_data)
        data = dashboard_data.data
        kpis = calculate_kpis(data, dashboard_data)
        tenure_column = dashboard_data.columns["tenure"]
        tenure_data = data.dropna(subset=[tenure_column]).copy()
        tenure_data["_tenure_group"] = tenure_data[tenure_column].map(tenure_group)
        summary = group_churn(tenure_data, "_tenure_group")
        insight = build_insight(summary, "Tenure group")

        self.assertAlmostEqual(kpis["churn_rate"] + kpis["retention_rate"], 100)
        for item in summary:
            if item["eligible"]:
                self.assertGreaterEqual(item["churn_rate"], 0)
                self.assertLessEqual(item["churn_rate"], 100)
                self.assertAlmostEqual(
                    item["churn_rate"],
                    item["churned"] / item["eligible"] * 100,
                )
        if insight["eligible"] is not None:
            self.assertGreaterEqual(insight["eligible"], MIN_INSIGHT_SAMPLE_SIZE)
            self.assertAlmostEqual(
                insight["rate"],
                insight["churned"] / insight["eligible"] * 100,
            )
            self.assertGreaterEqual(insight["rate"], 0)
            self.assertLessEqual(insight["rate"], 100)

    def test_retention_attention_rate_matches_combined_displayed_counts(self) -> None:
        data = pd.DataFrame(
            {
                dashboard_data.columns["contract"]: ["One Year"] * 20,
                dashboard_data.columns["payment"]: ["Credit Card"] * 20,
                dashboard_data.columns["tenure"]:
                    list(range(1, 6))
                    + list(range(8, 13))
                    + list(range(13, 23)),
                "_churn_status": ["Churned"] * 4
                + ["Retained"]
                + ["Churned"] * 3
                + ["Retained"] * 2
                + ["Retained"] * 10,
            }
        )
        kpis = {
            "churn_rate": 35,
            "revenue_at_risk": None,
            "churned_customers": 7,
        }

        attention = next(
            item
            for item in make_insights(data, dashboard_data, kpis)
            if item["dimension"] == "Retention attention"
        )

        self.assertEqual(attention["churned"], 7)
        self.assertEqual(attention["eligible"], 10)
        self.assertEqual(attention["rate"], 70)


if __name__ == "__main__":
    unittest.main()
