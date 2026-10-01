"""Optional AWS EventBridge publishing for showroom events."""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone

import boto3
from dotenv import load_dotenv


# Load .env before reading environment variables.
load_dotenv(override=True)


log = logging.getLogger("showroom.events")


AWS_REGION = os.getenv(
    "AWS_REGION",
    "us-east-1",
)

EVENT_BUS_NAME = os.getenv(
    "EVENT_BUS_NAME",
    "default",
)

EVENTBRIDGE_ENABLED = (
    os.getenv(
        "EVENTBRIDGE_ENABLED",
        "0",
    )
    == "1"
)


def publish_event(
    detail_type: str,
    detail: dict,
) -> bool:
    """
    Publish an event to AWS EventBridge.

    EventBridge is optional. When disabled, the application
    continues working normally without AWS credentials.
    """

    event = {
        **detail,
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
    }

    if not EVENTBRIDGE_ENABLED:
        log.info(
            "EventBridge disabled. Event not published: %s",
            detail_type,
        )
        return False

    try:
        client = boto3.client(
            "events",
            region_name=AWS_REGION,
        )

        response = client.put_events(
            Entries=[
                {
                    "Source": "autoelite.showroom",
                    "DetailType": detail_type,
                    "Detail": json.dumps(event),
                    "EventBusName": EVENT_BUS_NAME,
                }
            ]
        )

        failed = response.get(
            "FailedEntryCount",
            0,
        )

        if failed:
            log.error(
                "EventBridge failed to publish event: %s",
                response,
            )
            return False

        log.info(
            "Published EventBridge event: %s",
            detail_type,
        )

        return True

    except Exception:
        # Event publishing must not break the user's
        # main chat request.
        log.exception(
            "EventBridge publishing failed: %s",
            detail_type,
        )
        return False


def publish_test_drive_requested(
    session_id: str,
    car_name: str | None = None,
) -> bool:
    """Publish a test-drive request event."""

    return publish_event(
        detail_type="showroom.test_drive_requested",
        detail={
            "session_id": session_id,
            "car_name": car_name,
        },
    )