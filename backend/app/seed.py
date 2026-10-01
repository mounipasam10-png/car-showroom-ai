import json

from dotenv import load_dotenv

load_dotenv()

from .catalog import DATA_DIR  # noqa: E402
from .database import Base, SessionLocal, engine  # noqa: E402
from .models import Car  # noqa: E402


def main() -> None:
    # Create tables if they do not already exist.
    Base.metadata.create_all(bind=engine)

    # Find the existing cars.json file.
    cars_file = DATA_DIR / "cars.json"

    # Load cars from JSON.
    with cars_file.open("r", encoding="utf-8") as file:
        cars = json.load(file)

    # Insert or update cars in PostgreSQL.
    with SessionLocal() as db:
        for car_data in cars:
            db.merge(Car(**car_data))

        db.commit()

    print(f"Seeded {len(cars)} cars into PostgreSQL")


if __name__ == "__main__":
    main()