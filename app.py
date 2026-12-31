
from flask import (
    Flask, render_template, request, send_file,
    abort, redirect, url_for
)
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
from pathlib import Path
from datetime import datetime
import uuid
import io

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer,
    Image as PDFImage, Table, TableStyle
)

from database import db, Prediction

app = Flask(__name__)

app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///predictions.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db.init_app(app)

with app.app_context():
    db.create_all()

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "defect_model.keras"
CLASS_PATH = BASE_DIR / "model" / "class_names.txt"
UPLOAD_DIR = BASE_DIR / "static" / "uploads"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

model = load_model(MODEL_PATH)
class_names = CLASS_PATH.read_text().splitlines()


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    confidence = None
    image_url = None
    prediction_id = None
    severity = None

    saved_id = request.args.get("prediction_id", type=int)

    if request.method == "GET" and saved_id is not None:
        record = db.session.get(Prediction, saved_id)

        if record is not None:
            result = record.result
            confidence = record.confidence
            image_url = f"uploads/{record.image_filename}"
            prediction_id = record.id
            severity = record.severity

    if request.method == "POST":
        file = request.files.get("image")

        if file and file.filename:
            try:
                image = Image.open(file).convert("RGB")
                image = image.resize((128, 128))

                img_array = np.array(image, dtype=np.float32)
                img_array = np.expand_dims(img_array, axis=0)

                prediction = float(
                    model.predict(img_array, verbose=0)[0][0]
                )

                if prediction >= 0.5:
                    result = class_names[1]
                    confidence = prediction * 100
                else:
                    result = class_names[0]
                    confidence = (1 - prediction) * 100

                filename = f"{uuid.uuid4().hex}.jpg"
                save_path = UPLOAD_DIR / filename
                image.save(save_path)

                image_url = f"uploads/{filename}"

                prediction_time = datetime.now().strftime(
                    "%d-%m-%Y %I:%M %p"
                )

                new_prediction = Prediction(
                    result=result,
                    confidence=round(confidence, 2),
                    image_filename=filename,
                    prediction_time=prediction_time
                )

                db.session.add(new_prediction)
                db.session.commit()

                prediction_id = new_prediction.id

            except Exception as e:
                db.session.rollback()
                result = f"Error: {e}"

    history_records = Prediction.query.order_by(
        Prediction.id.desc()
    ).all()

    history = [
        {
            "id": item.id,
            "result": item.result,
            "confidence": item.confidence,
            "time": item.prediction_time,
            "severity": item.severity
        }
        for item in history_records
    ]

    return render_template(
        "index.html",
        result=result,
        confidence=confidence,
        image_url=image_url,
        history=history,
        prediction_id=prediction_id,
        severity=severity
    )


@app.route("/save_severity/<int:prediction_id>", methods=["POST"])
def save_severity(prediction_id):
    record = db.session.get(Prediction, prediction_id)

    if record is None:
        abort(404)

    normalized = record.result.lower().replace("_", "-").strip()

    if normalized != "defective":
        abort(400, description="Severity is only for defective products.")

    severity = request.form.get("severity", "").strip()

    if severity not in ("Low", "Medium", "High"):
        abort(400, description="Invalid severity level.")

    record.severity = severity
    db.session.commit()

    return redirect(url_for("index", prediction_id=record.id))


@app.route("/download_report/<int:prediction_id>")
def download_report(prediction_id):

    record = db.session.get(Prediction, prediction_id)

    if record is None:
        abort(404)

    pdf_buffer = io.BytesIO()

    document = SimpleDocTemplate(
        pdf_buffer,
        pagesize=A4,
        rightMargin=50,
        leftMargin=50,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        textColor=colors.HexColor("#244d7c"),
        fontSize=20,
        alignment=1,
        spaceAfter=12
    )

    normal_style = styles["Normal"]
    story = []

    story.append(Paragraph(
        "PRODUCT INSPECTION REPORT",
        title_style
    ))

    story.append(Paragraph(
        "AI-Based Smart Defect Detection and Quality Inspection System",
        ParagraphStyle(
            "Subtitle",
            parent=normal_style,
            alignment=1,
            textColor=colors.grey
        )
    ))

    story.append(Spacer(1, 25))

    result_text = record.result.replace("_", " ")

    report_data = [
        ["Inspection Details", "Value"],
        ["Inspection ID", str(record.id)],
        ["Product Result", result_text],
        ["Confidence", f"{record.confidence:.2f}%"],
        ["Date & Time", record.prediction_time]
    ]

    if record.result.lower().strip() == "defective":
        report_data.append([
            "Severity (Manual)",
            record.severity or "Not selected"
        ])

    report_table = Table(
        report_data,
        colWidths=[2 * inch, 3.5 * inch]
    )

    report_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dcecff")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#244d7c")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.7, colors.HexColor("#cbdced")),
        ("PADDING", (0, 0), (-1, -1), 10),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
    ]))

    story.append(report_table)
    story.append(Spacer(1, 25))

    image_path = UPLOAD_DIR / record.image_filename

    if image_path.exists():
        story.append(Paragraph(
            "Inspected Product Image",
            styles["Heading2"]
        ))

        product_image = PDFImage(str(image_path))
        product_image.drawWidth = 3 * inch
        product_image.drawHeight = 3 * inch
        product_image.hAlign = "CENTER"

        story.append(product_image)

    story.append(Spacer(1, 25))

    story.append(Paragraph(
        "Generated by AI Smart Defect Detection System",
        ParagraphStyle(
            "Footer",
            parent=normal_style,
            alignment=1,
            textColor=colors.grey,
            fontSize=9
        )
    ))

    document.build(story)
    pdf_buffer.seek(0)

    return send_file(
        pdf_buffer,
        as_attachment=True,
        download_name=f"inspection_report_{record.id}.pdf",
        mimetype="application/pdf"
    )


@app.route("/dashboard")
def dashboard():

    records = Prediction.query.order_by(
        Prediction.id.desc()
    ).all()

    total = len(records)

    defective = sum(
        1 for item in records
        if item.result.lower() == "defective"
    )

    non_defective = sum(
        1 for item in records
        if item.result.lower() == "non_defective"
    )

    history = [
        {
            "id": item.id,
            "result": item.result,
            "confidence": item.confidence,
            "time": item.prediction_time,
            "severity": item.severity
        }
        for item in records
    ]

    return render_template(
        "dashboard.html",
        total=total,
        defective=defective,
        non_defective=non_defective,
        history=history
    )


if __name__ == "__main__":
    app.run(debug=True)
