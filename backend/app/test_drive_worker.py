"""SQS worker for asynchronously processing test-drive requests."""

from __future__ import annotations

import json
import logging
import os
import time

import boto3
from dotenv import load_dotenv


load_dotenv(override=True)

log = logging.getLogger("showroom.test_drive_worker")

AWS_REGION = os.getenv(
    "AWS_REGION",
    "us-east-1",
)

SQS_QUEUE_URL = os.getenv(
    "SQS_QUEUE_URL",
    "https://sqs.us-east-1.amazonaws.com/"
    "142310301724/autoelite-test-drive-requests",
)


class TestDriveWorker:
    """Consume test-drive request events from SQS."""

    def __init__(self) -> None:
        self.sqs = boto3.client(
            "sqs",
            region_name=AWS_REGION,
        )

    def process_event(
        self,
        event: dict,
    ) -> bool:
        """Process one EventBridge test-drive event."""

        detail_type = event.get("detail-type")

        if detail_type != "showroom.test_drive_requested":
            log.warning(
                "Ignoring unsupported event type: %s",
                detail_type,
            )
            return True

        detail = event.get("detail", {})

        session_id = detail.get("session_id")
        car_name = detail.get("car_name")

        if not session_id or not car_name:
            log.error(
                "Invalid test-drive event: %s",
                event,
            )
            return False

        # This represents the asynchronous business process.
        # Later this could write to PostgreSQL, send an email,
        # call a CRM, or invoke another service.
        print(
            "\nTEST DRIVE REQUEST PROCESSED"
        )
        print(
            f"Session: {session_id}"
        )
        print(
            f"Car: {car_name}"
        )

        return True

    def process_message(
        self,
        message: dict,
    ) -> bool:
        """Decode and process one SQS message."""

        try:
            body = json.loads(
                message["Body"]
            )

            return self.process_event(body)

        except Exception:
            log.exception(
                "Failed to process SQS message."
            )
            return False

    def poll_once(self) -> int:
        """Read and process one batch of SQS messages."""

        response = self.sqs.receive_message(
            QueueUrl=SQS_QUEUE_URL,
            MaxNumberOfMessages=10,
            WaitTimeSeconds=5,
            VisibilityTimeout=30,
        )

        messages = response.get(
            "Messages",
            [],
        )

        processed = 0

        for message in messages:
            success = self.process_message(
                message
            )

            if not success:
                continue

            self.sqs.delete_message(
                QueueUrl=SQS_QUEUE_URL,
                ReceiptHandle=message[
                    "ReceiptHandle"
                ],
            )

            processed += 1

        return processed

    def run_forever(self) -> None:
        """Continuously poll SQS for new events."""

        print(
            "AutoElite test-drive worker started."
        )
        print(
            f"Queue: {SQS_QUEUE_URL}"
        )

        while True:
            try:
                processed = self.poll_once()

                if processed:
                    print(
                        f"Processed {processed} message(s)."
                    )

            except KeyboardInterrupt:
                print(
                    "\nWorker stopped."
                )
                break

            except Exception:
                log.exception(
                    "Worker polling failed."
                )
                time.sleep(5)


def main() -> None:
    worker = TestDriveWorker()
    worker.run_forever()


if __name__ == "__main__":
    main()