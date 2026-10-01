from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import re
from recommender import recommend_advanced

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

user_sessions = {}

FIELDS = {
    "budget": "What is your budget? (Example: 30000 or 30k)",
    "type": "What type of car? (SUV, Sedan, Hatchback, Truck, or EV)",
    "fuel": "Preferred fuel type? (Petrol, Diesel, Hybrid, or Electric)",
    "usage": "What will you use it for? (city, family, long trips, off-road)"
}

REQUIRED_FIELDS = ["budget", "type"]

class ChatRequest(BaseModel):
    message: str

def extract_budget(message):
    message = message.replace(",", "")
    match = re.search(r"(\d+)\s*k", message)
    if match:
        return int(match.group(1)) * 1000
    match = re.search(r"\d+", message)
    if match:
        return int(match.group())
    return None

@app.post("/chat")
def chat(req: ChatRequest):
    user_id = "default_user"

    if user_id not in user_sessions:
        user_sessions[user_id] = {}

    state = user_sessions[user_id]
    message = req.message.lower()

    # Greetings
    if any(word in message for word in ["hi", "hello", "hey", "hii", "hai"]):
        return {"reply": "Hello! I can help you find the perfect car. What is your budget?"}

    # General questions
    if "contact" in message:
        return {"reply": "Contact us at support@autoelite.com or call 1-800-AUTO-ELITE."}

    if "help" in message:
        return {"reply": "I can help you choose a car based on budget, type, fuel, and usage. Try: 'I want a hybrid SUV under 35k'."}

    if "test drive" in message or "book" in message or "appointment" in message:
        return {"reply": "To book a test drive, call 1-800-AUTO-ELITE or email bookings@autoelite.com."}

    # Follow-up
    follow_words = ["another", "more", "next", "other", "else", "show me more"]
    if any(word in message for word in follow_words):
        return {"reply": recommend_advanced(state, more=True)}

    # Extract budget
    budget = extract_budget(message)
    if budget:
        state["budget"] = budget

    # Extract type
    type_keywords = {
        "suv": "suv", "sedan": "sedan",
        "hatch": "hatchback", "hatchback": "hatchback",
        "truck": "truck", "pickup": "truck",
        "ev": "ev", "electric": "ev", "crossover": "suv"
    }
    for key, val in type_keywords.items():
        if key in message:
            state["type"] = val

    # Extract fuel
    fuel_keywords = ["petrol", "gasoline", "diesel", "hybrid", "electric"]
    for f in fuel_keywords:
        if f in message:
            state["fuel"] = "petrol" if f == "gasoline" else f

    # Extract usage
    usage_keywords = {
        "family": "family", "city": "city",
        "trip": "long trips", "long": "long trips",
        "offroad": "off-road", "off-road": "off-road", "commute": "city"
    }
    for key, val in usage_keywords.items():
        if key in message:
            state["usage"] = val

    # Check required fields
    for field in REQUIRED_FIELDS:
        if field not in state:
            return {"reply": FIELDS[field]}

    # Check optional fields
    for field in FIELDS:
        if field not in state:
            return {"reply": FIELDS[field]}

    # Conflict check
    if state.get("type") == "ev" and state.get("fuel") == "petrol":
        return {"reply": "Electric cars don't use petrol. Do you want an EV or a petrol car?"}

    # Recommend
    result = recommend_advanced(state)
    user_sessions[user_id] = {}

    return {"reply": result}