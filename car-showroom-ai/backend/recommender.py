import json

def recommend_advanced(state, more=False):
    with open("data/cars.json") as f:
        cars = json.load(f)

    results = []

    for car in cars:
        price = int(car["price"].replace("$", "").replace(",", ""))

        # Budget filter
        if "budget" in state and price > state["budget"]:
            continue

        # Type filter
        car_type = car["type"].lower()
        if "type" in state:
            state_type = state["type"].lower()
            if state_type == "ev":
                if car_type != "ev":
                    continue
            elif state_type not in car_type:
                continue

        # Fuel filter
        if "fuel" in state:
            if state.get("type") == "ev":
                if car["fuel"] != "electric":
                    continue
            else:
                if state["fuel"] not in car["fuel"].lower():
                    continue

        results.append(f"{car['name']} ({car['price']} · {car['fuel']})")

    if not results:
        return "No exact match found. Try adjusting your budget or preferences."

    if len(results) == 1:
        return f"Best match: {results[0]}. Want to try different preferences for more options?"

    if "shown_index" not in state:
        state["shown_index"] = 0

    start = state["shown_index"]
    end = start + 2
    selected = results[start:end]
    state["shown_index"] = end

    if not selected:
        return "No more options. Try different preferences."

    if start == 0:
        return "Best matches: " + ", ".join(selected)

    return "More options: " + ", ".join(selected)