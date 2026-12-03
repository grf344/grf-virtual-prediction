
import os
import re
import math
import logging
from datetime import datetime, timezone

from flask import Flask, jsonify, request
from PIL import Image, ImageOps, ImageEnhance

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("grf_prediction")

APP_NAME = "GRF VIRTUAL PREDICTION"
VERSION = "1.0.0"

# ----------------------------------
# BASIC SETTINGS
# ----------------------------------

MAX_GOALS = 8
MAX_LAMBDA = 6.0


def response_error(message, code=400):
    return jsonify({
        "status": "error",
        "message": message
    }), code


def safe_float(value, default=None):
    try:
        number = float(value)
        if not math.isfinite(number):
            return default
        return number
    except (TypeError, ValueError):
        return default


def clamp(value, low, high):
    return max(low, min(high, value))


def poisson_probability(goals, expected_goals):
    if expected_goals < 0:
        return 0.0

    return (
        math.exp(-expected_goals)
        * expected_goals ** goals
        / math.factorial(goals)
    )


# ----------------------------------
# PROBABILITY ENGINE
# ----------------------------------

def score_matrix(home_xg, away_xg):
    matrix = []

    for home_goals in range(MAX_GOALS + 1):
        row = []

        for away_goals in range(MAX_GOALS + 1):
            probability = (
                poisson_probability(home_goals, home_xg)
                * poisson_probability(away_goals, away_xg)
            )
            row.append(probability)

        matrix.append(row)

    total = sum(sum(row) for row in matrix)

    if total <= 0:
        raise ValueError("Unable to calculate score probabilities")

    return [
        [value / total for value in row]
        for row in matrix
    ]


def market_probabilities(matrix):
    home = 0.0
    draw = 0.0
    away = 0.0

    over_15 = 0.0
    over_25 = 0.0
    under_25 = 0.0

    for h, row in enumerate(matrix):
        for a, probability in enumerate(row):

            if h > a:
                home += probability
            elif h == a:
                draw += probability
            else:
                away += probability

            total_goals = h + a

            if total_goals >= 2:
                over_15 += probability

            if total_goals >= 3:
                over_25 += probability

            if total_goals <= 2:
                under_25 += probability

    return {
        "home": home,
        "draw": draw,
        "away": away,
        "over_1_5": over_15,
        "over_2_5": over_25,
        "under_2_5": under_25
    }


# ----------------------------------
# ODDS-BASED ESTIMATION
# ----------------------------------

def implied_probabilities(data):
    odds = [
        safe_float(data.get("home_odds")),
        safe_float(data.get("draw_odds")),
        safe_float(data.get("away_odds"))
    ]

    if any(x is None or x <= 1 for x in odds):
        return None

    raw = [1 / x for x in odds]
    total = sum(raw)

    return [x / total for x in raw]


def estimate_xg(data):
    home_xg = safe_float(data.get("home_xg"))
    away_xg = safe_float(data.get("away_xg"))

    if home_xg is not None and away_xg is not None:
        return (
            clamp(home_xg, 0.05, MAX_LAMBDA),
            clamp(away_xg, 0.05, MAX_LAMBDA),
            "manual_expected_goals"
        )

    # Estimate expected goals by fitting
    # the model to 1X2 market probabilities.

    target = implied_probabilities(data)

    if target is not None:
        best_error = float("inf")
        best_pair = (1.35, 1.10)

        for h_step in range(10, 351, 5):
            h = h_step / 100

            for a_step in range(10, 351, 5):
                a = a_step / 100

                matrix = score_matrix(h, a)
                probs = market_probabilities(matrix)

                error = (
                    (probs["home"] - target[0]) ** 2
                    + (probs["draw"] - target[1]) ** 2
                    + (probs["away"] - target[2]) ** 2
                )

                if error < best_error:
                    best_error = error
                    best_pair = (h, a)

        return best_pair[0], best_pair[1], "odds_fitted_poisson"

    # Fallback assumptions when no statistics or odds
    # are supplied. These are NOT match-specific evidence.

    return 1.35, 1.10, "generic_fallback"


# ----------------------------------
# SINGLE CORRECT SCORE
# ----------------------------------

def select_one_score(matrix):
    best_score = (0, 0)
    best_probability = -1

    for h, row in enumerate(matrix):
        for a, probability in enumerate(row):
            if probability > best_probability:
                best_probability = probability
                best_score = (h, a)

    return {
        "home_goals": best_score[0],
        "away_goals": best_score[1],
        "score": f"{best_score[0]}-{best_score[1]}",
        "model_probability": round(best_probability * 100, 2)
    }


# ----------------------------------
# PREDICTION CONFIDENCE
# ----------------------------------

def confidence_label(score_probability, data_quality):
    if data_quality == "generic_fallback":
        return {
            "level": "LOW",
            "score": 0,
            "explanation": "Insufficient match-specific information."
        }

    if score_probability >= 0.20:
        level = "HIGH"
    elif score_probability >= 0.12:
        level = "MODERATE"
    else:
        level = "LOW"

    return {
        "level": level,
        "score": round(score_probability * 100, 2),
        "explanation": (
            "Model confidence is not a guarantee "
            "of the actual match result."
        )
    }


# ----------------------------------
# MAIN PREDICTION FUNCTION
# ----------------------------------

def generate_prediction(data):

    home_team = str(
        data.get("home_team", "Home Team")
    ).strip()[:80]

    away_team = str(
        data.get("away_team", "Away Team")
    ).strip()[:80]

    if not home_team or not away_team:
        raise ValueError("Both team names are required")

    home_xg, away_xg, source = estimate_xg(data)

    matrix = score_matrix(home_xg, away_xg)

    probabilities = market_probabilities(matrix)

    final_score = select_one_score(matrix)

    confidence = confidence_label(
        final_score["model_probability"] / 100,
        source
    )

    def percentage(value):
        return round(value * 100, 2)

    return {
        "engine": APP_NAME,
        "version": VERSION,
        "match": {
            "home_team": home_team,
            "away_team": away_team
        },
        "prediction": {
            "correct_score": final_score["score"],
            "home_goals": final_score["home_goals"],
            "away_goals": final_score["away_goals"],
            "score_probability": final_score["model_probability"]
        },
        "probabilities": {
            "home_win": percentage(probabilities["home"]),
            "draw": percentage(probabilities["draw"]),
            "away_win": percentage(probabilities["away"]),
            "over_1_5": percentage(probabilities["over_1_5"]),
            "over_2_5": percentage(probabilities["over_2_5"]),
            "under_2_5": percentage(probabilities["under_2_5"])
        },
        "expected_goals": {
            "home": round(home_xg, 2),
            "away": round(away_xg, 2)
        },
        "confidence": confidence,
        "model": source,
        "disclaimer": (
            "Probabilistic prediction only. "
            "No guaranteed outcomes."
        ),
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat()
    }


# ----------------------------------
# SCREENSHOT SCANNER
# ----------------------------------

def scan_screenshot(image_file):

    try:
        import pytesseract
    except ImportError:
        raise RuntimeError(
            "pytesseract is not installed on the server."
        )

    try:
        image = Image.open(image_file).convert("RGB")
    except Exception:
        raise ValueError("Invalid image file.")

    image = ImageOps.grayscale(image)
    image = ImageOps.autocontrast(image)
    image = ImageEnhance.Contrast(image).enhance(2)

    text = pytesseract.image_to_string(image)

    if not text.strip():
        raise ValueError(
            "No readable text found. Upload a clearer screenshot."
        )

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    return {
        "recognized_text": text[:5000],
        "recognized_lines": lines[:50],
        "next_step": (
            "Confirm the recognized teams and enter "
            "verified match information before prediction."
        )
    }


# ----------------------------------
# API ROUTES
# ----------------------------------

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "name": APP_NAME,
        "version": VERSION,
        "status": "running",
        "message": "GRF prediction engine is online."
    })


@app.route("/api/status", methods=["GET"])
def status():
    return jsonify({
        "name": APP_NAME,
        "version": VERSION,
        "status": "online",
        "features": [
            "Single correct score",
            "Poisson prediction model",
            "Odds fitted probabilities",
            "Home Draw Away",
            "Over and Under goals",
            "Screenshot OCR scanner",
            "Confidence assessment"
        ],
        "endpoints": [
            "/api/status",
            "/api/predict",
            "/api/predict/sample",
            "/api/scan"
        ]
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return response_error(
            "Send match information as JSON."
        )

    try:
        result = generate_prediction(data)
        return jsonify(result)

    except ValueError as error:
        return response_error(str(error))

    except Exception:
        logger.exception("Prediction error")
        return response_error(
            "Prediction engine encountered an error.", 500
        )


@app.route("/api/predict/sample", methods=["GET"])
def sample_prediction():
    sample = {
        "home_team": "Team A",
        "away_team": "Team B",
        "home_xg": 1.65,
        "away_xg": 1.10
    }

    try:
        return jsonify(generate_prediction(sample))
    except Exception:
        logger.exception("Sample prediction error")
        return response_error("Sample test failed.", 500)


@app.route("/api/scan", methods=["POST"])
def scan():
    if "image" not in request.files:
        return response_error(
            "Upload an image using the field name 'image'."
        )

    image = request.files["image"]

    if not image.filename:
        return response_error("No image selected.")

    extension = image.filename.rsplit(".", 1)[-1].lower()

    if extension not in ["png", "jpg", "jpeg", "webp"]:
        return response_error(
            "Only PNG, JPG, JPEG and WEBP images are supported."
        )

    try:
        result = scan_screenshot(image)
        return jsonify({
            "status": "success",
            "scanner": "GRF Screenshot OCR",
            "scan": result
        })

    except (ValueError, RuntimeError) as error:
        return response_error(str(error))

    except Exception:
        logger.exception("Screenshot scanning error")
        return response_error(
            "Screenshot scanning failed.", 500
        )


# ----------------------------------
# ERROR HANDLERS
# ----------------------------------

@app.errorhandler(413)
def file_too_large(error):
    return response_error(
        "Image is too large. Maximum size is 5 MB.",
        413
    )


@app.errorhandler(404)
def not_found(error):
    return response_error("API route not found.", 404)


# ----------------------------------
# START SERVER
# ----------------------------------

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
      )
      
