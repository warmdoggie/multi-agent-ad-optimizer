"""Seed ClickHouse with demo data for local live-mode runs."""

from __future__ import annotations

import os

from dotenv import load_dotenv

from .clickhouse_client import ClickHouseClient
from .mock_data import generate_full_mock_dataset


def _dump(model: object) -> dict:
    return model.model_dump() if hasattr(model, "model_dump") else dict(model)


def main() -> None:
    load_dotenv()
    os.environ["RUN_MODE"] = "live"
    client = ClickHouseClient()
    dataset = generate_full_mock_dataset()

    for table in (
        "campaign_creative_stats_mv",
        "hourly_stats_mv",
        "ad_events",
        "campaigns",
        "creatives",
        "audience_profiles",
        "bid_logs",
    ):
        client.execute(f"TRUNCATE TABLE IF EXISTS {table}")

    client.insert_campaigns([_dump(campaign) for campaign in dataset["campaigns"]])
    client.insert_creatives([_dump(creative) for creative in dataset["creatives"]])
    client.insert_audience_profiles([_dump(profile) for profile in dataset["audiences"]])
    client.insert_events([_dump(event) for event in dataset["events"]])

    rows = client.get_campaign_metrics()
    print(
        "Seeded ClickHouse: "
        f"{len(dataset['campaigns'])} campaigns, "
        f"{len(dataset['creatives'])} creatives, "
        f"{len(dataset['events'])} events, "
        f"{len(rows)} metric rows."
    )


if __name__ == "__main__":
    main()
