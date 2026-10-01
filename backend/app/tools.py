"""Tool layer for grounded showroom actions and inventory access."""

from __future__ import annotations

import json

from . import catalog
from .events import publish_test_drive_requested
from .retriever import get_retriever


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_cars",
            "description": (
                "Search the AutoElite inventory. Use this for any "
                "recommendation, cheapest, best mpg, most cargo, "
                "or most seats request."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "max_price": {
                        "type": "integer",
                        "description": "Maximum price in USD",
                    },
                    "car_type": {
                        "type": "string",
                        "enum": [
                            "SUV",
                            "Sedan",
                            "Hatchback",
                            "Truck",
                            "EV",
                        ],
                    },
                    "fuel": {
                        "type": "string",
                        "enum": [
                            "petrol",
                            "diesel",
                            "hybrid",
                            "electric",
                        ],
                    },
                    "usage": {
                        "type": "string",
                        "enum": [
                            "family",
                            "city",
                            "long trips",
                            "off-road",
                            "work",
                        ],
                    },
                    "min_seats": {
                        "type": "integer",
                    },
                    "sort_by": {
                        "type": "string",
                        "enum": list(catalog.SORTS),
                        "description": "Default best_match",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max results, default 3",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_car_details",
            "description": (
                "Get full details for one car by name."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                    }
                },
                "required": [
                    "name",
                ],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_cars",
            "description": (
                "Compare two or more cars side by side."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "names": {
                        "type": "array",
                        "items": {
                            "type": "string",
                        },
                        "minItems": 2,
                    }
                },
                "required": [
                    "names",
                ],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": (
                "Retrieve showroom FAQ and car-description passages "
                "for financing, trade-ins, warranty, EV charging, "
                "hybrid vs petrol, hours, and other showroom questions."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                    }
                },
                "required": [
                    "query",
                ],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "request_test_drive",
            "description": (
                "Request a test drive for a specific car. "
                "Use this only when the user explicitly asks "
                "to request or schedule a test drive."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "car_name": {
                        "type": "string",
                        "description": (
                            "Exact name of the car the user "
                            "wants to test drive."
                        ),
                    },
                },
                "required": [
                    "car_name",
                ],
            },
        },
    },
]


def run_tool(
    name: str,
    args: dict,
) -> dict:
    """
    Execute a tool call.

    Errors are returned as data instead of crashing
    the chat request.
    """

    try:
        if name == "search_cars":
            cars = catalog.search_cars(
                max_price=args.get("max_price"),
                car_type=args.get("car_type"),
                fuel=args.get("fuel"),
                usage=args.get("usage"),
                min_seats=args.get("min_seats"),
                sort_by=args.get(
                    "sort_by",
                    "best_match",
                ),
                limit=min(
                    int(args.get("limit") or 3),
                    8,
                ),
            )

            return {
                "count": len(cars),
                "cars": [
                    catalog.public_car(car)
                    for car in cars
                ],
            }

        if name == "get_car_details":
            car = (
                catalog.get_car(args["name"])
                or next(
                    iter(
                        catalog.find_cars_in_text(
                            args["name"]
                        )
                    ),
                    None,
                )
            )

            if car:
                return {
                    "car": catalog.public_car(car)
                }

            return {
                "error": (
                    f"No car named '{args['name']}' "
                    "in inventory"
                )
            }

        if name == "compare_cars":
            cars = []

            for car_name in args["names"]:
                car = (
                    catalog.get_car(car_name)
                    or next(
                        iter(
                            catalog.find_cars_in_text(
                                car_name
                            )
                        ),
                        None,
                    )
                )

                if car:
                    cars.append(car)

            if len(cars) >= 2:
                return {
                    "cars": [
                        catalog.public_car(car)
                        for car in cars
                    ]
                }

            return {
                "error": (
                    "Need at least two valid car names"
                )
            }

        if name == "search_knowledge":
            passages = get_retriever().search(
                args["query"],
                3,
            )

            return {
                "passages": passages
            }

        if name == "request_test_drive":
            session_id = args["session_id"]
            car_name = args["car_name"]

            car = (
                catalog.get_car(car_name)
                or next(
                    iter(
                        catalog.find_cars_in_text(
                            car_name
                        )
                    ),
                    None,
                )
            )

            if not car:
                return {
                    "success": False,
                    "status": "invalid_car",
                    "error": (
                        f"No car named '{car_name}' "
                        "in inventory"
                    ),
                }

            published = publish_test_drive_requested(
                session_id=session_id,
                car_name=car["name"],
            )

            return {
                "success": published,
                "car_name": car["name"],
                "event_published": published,
                "status": (
                    "submitted"
                    if published
                    else "not_submitted"
                ),
                "message": (
                    "Test-drive request submitted."
                    if published
                    else (
                        "Test-drive request could not be submitted "
                        "because event publishing is currently disabled."
                    )
                ),
            }

        return {
            "error": f"Unknown tool {name}"
        }

    except Exception as exc:  # noqa: BLE001
        return {
            "success": False,
            "error": (
                f"{type(exc).__name__}: {exc}"
            ),
        }


def run_tool_json(
    name: str,
    raw_args: str,
) -> str:
    """Execute a tool call using JSON arguments."""

    try:
        args = json.loads(
            raw_args or "{}"
        )

    except json.JSONDecodeError:
        return json.dumps(
            {
                "success": False,
                "error": (
                    "Invalid JSON arguments"
                ),
            }
        )

    return json.dumps(
        run_tool(
            name,
            args,
        )
    )