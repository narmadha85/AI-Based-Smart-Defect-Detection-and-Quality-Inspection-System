from app import app
from database import db, Prediction
from sqlalchemy import inspect, text

with app.app_context():
    table = Prediction.__tablename__
    columns = [c["name"] for c in inspect(db.engine).get_columns(table)]

    if "severity" not in columns:
        with db.engine.begin() as conn:
            conn.execute(text(f'ALTER TABLE "{table}" ADD COLUMN severity VARCHAR(20)'))
        print("Severity column added successfully!")
    else:
        print("Severity column already exists.")