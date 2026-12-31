from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    result = db.Column(db.String(100), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    image_filename = db.Column(db.String(255), nullable=False)
    prediction_time = db.Column(db.String(50), nullable=False)
    severity = db.Column(db.String(20), nullable=True)