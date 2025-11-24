import os
import traceback
from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np

import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


joblib_available = True
try:
    from joblib import load as load_with_joblib
except ImportError:
    joblib_available = False

import pickle


SERVER_PORT = int(os.environ.get("PORT", 5000))

flask_app = Flask(__name__)
CORS(flask_app)


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILEPATH = os.path.join(CURRENT_DIR, "modelo_regresion_logistica.pkl")
SCALER_FILEPATH = os.path.join(CURRENT_DIR, "scaler.pkl")


def load_serialized_object(filepath):
    """Carga un objeto desde disco, primero con joblib (si está disponible), luego con pickle."""
    if joblib_available:
        try:
            return load_with_joblib(filepath)
        except Exception:
            pass  

    with open(filepath, 'rb') as file:
        return pickle.load(file)



try:
    prediction_model = load_serialized_object(MODEL_FILEPATH)
except Exception as load_error:
    print(f"[ERROR] Falló la carga del modelo en {MODEL_FILEPATH}: {load_error}")
    prediction_model = None

try:
    feature_scaler = load_serialized_object(SCALER_FILEPATH)
except Exception as load_error:
    print(f"[ADVERTENCIA] No se cargó el escalador en {SCALER_FILEPATH}: {load_error}")
    feature_scaler = None


@flask_app.route("/")
def home():
    return jsonify({
        "status": "ok",
        "message": "API de predicción lista. Envía una solicitud POST a /predict con un JSON como {\"features\": [...]} o un objeto con nombres de características."
    })


def convert_input_to_array(input_data):
    """Transforma el JSON de entrada en un array NumPy de forma (1, n_features)."""
    if not isinstance(input_data, dict):
        raise ValueError("El cuerpo de la solicitud debe ser un objeto JSON.")

    
    if "features" in input_data:
        feature_list = input_data["features"]
        if not isinstance(feature_list, list):
            raise ValueError("El campo 'features' debe ser una lista de números.")
        return np.array(feature_list, dtype=np.float64).reshape(1, -1)

    
    input_dict = input_data

 
    if hasattr(prediction_model, 'feature_names_in_'):
        expected_features = list(prediction_model.feature_names_in_)
        try:
            ordered_values = [float(input_dict[name]) for name in expected_features]
            return np.array(ordered_values, dtype=np.float64).reshape(1, -1)
        except (KeyError, ValueError, TypeError):
            pass 

    sorted_keys = sorted(input_dict.keys())
    try:
        numeric_values = [float(input_dict[key]) for key in sorted_keys]
    except (ValueError, TypeError) as e:
        raise ValueError("Todos los valores deben ser numéricos.") from e

    return np.array(numeric_values, dtype=np.float64).reshape(1, -1)


@flask_app.route("/predict", methods=["POST"])
def run_prediction():
    if prediction_model is None:
        return jsonify({"error": "El modelo no está disponible en el servidor."}), 500

    try:
        payload = request.get_json(force=True)
    except Exception:
        return jsonify({"error": "El cuerpo de la solicitud no es JSON válido o falta el encabezado Content-Type."}), 400

    try:
        input_array = convert_input_to_array(payload)

        if feature_scaler is not None:
            try:
                input_array = feature_scaler.transform(input_array)
            except Exception as e:
                print(f"[ADVERTENCIA] Falló la transformación del escalador: {e}")


        class_prediction = prediction_model.predict(input_array)
        raw_class = int(class_prediction[0])


        class_to_label = {0: "Vive", 2: "Muere"}
        readable_label = class_to_label.get(raw_class, f"Clase {raw_class}")


        prob_output = None
        if hasattr(prediction_model, "predict_proba"):
            probabilities = prediction_model.predict_proba(input_array)[0]
            prob_output = {
                "Vive": float(probabilities[0]),
                "Muere": float(probabilities[1])
            }

        return jsonify({
            "prediction": readable_label,
            "prediction_raw": raw_class,
            "probabilities": prob_output
        })

    except ValueError as input_error:
        return jsonify({"error": str(input_error)}), 400
    except Exception as internal_error:
        traceback.print_exc()
        return jsonify({"error": "Error interno durante la predicción", "detail": str(internal_error)}), 500


if __name__ == "__main__":
    flask_app.run(host="0.0.0.0", port=SERVER_PORT, debug=True)
  