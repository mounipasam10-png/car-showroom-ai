"""RAG retrieval evaluation for the AutoElite showroom."""

from __future__ import annotations

from dotenv import load_dotenv

from app.agent_graph import get_agent_graph

load_dotenv()


EVAL_CASES = [
    {
        "question": "I need a roomy SUV for my family and luggage.",
        "expected": [
            "Honda CR-V",
            "Hyundai Tucson",
        ],
    },
    {
        "question": "What cars are good for carrying a lot of cargo?",
        "expected": [
            "Honda CR-V",
            "Ford F-150",
        ],
    },
    {
        "question": "I want a practical family car.",
        "expected": [
            "Honda CR-V",
            "Hyundai Tucson",
            "Honda Accord",
        ],
    },
]


def calculate_recall(
    expected: list[str],
    retrieved: list[str],
) -> float:
    """Calculate Recall@K for one evaluation case."""

    expected_set = set(expected)
    retrieved_set = set(retrieved)

    relevant_retrieved = expected_set.intersection(
        retrieved_set
    )

    if not expected_set:
        return 0.0

    return len(relevant_retrieved) / len(expected_set)


def run_evaluation() -> None:
    agent_graph = get_agent_graph()

    recall_scores = []

    for case in EVAL_CASES:
        question = case["question"]
        expected = case["expected"]

        results = agent_graph.run(question)

        retrieved = [
            document.get("title", "")
            for document in results
        ]

        recall = calculate_recall(
            expected,
            retrieved,
        )

        recall_scores.append(recall)

        print("\n" + "=" * 60)

        print("QUESTION:")
        print(question)

        print("\nEXPECTED:")
        print(expected)

        print("\nRETRIEVED:")
        print(retrieved)

        print("\nRECALL@3:")
        print(f"{recall:.2%}")

    average_recall = (
        sum(recall_scores) / len(recall_scores)
        if recall_scores
        else 0.0
    )

    print("\n" + "=" * 60)
    print("RAG EVALUATION SUMMARY")
    print("=" * 60)

    print(
        f"Evaluation cases: {len(EVAL_CASES)}"
    )

    print(
        f"Average Recall@3: {average_recall:.2%}"
    )


if __name__ == "__main__":
    run_evaluation()