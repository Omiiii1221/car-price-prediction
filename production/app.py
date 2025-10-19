from flask import Flask, request, render_template, redirect, url_for # type: ignore
import numpy as np # type: ignore
import joblib # type: ignore
import pandas as pd # type: ignore
from datetime import datetime
from werkzeug.middleware.proxy_fix import ProxyFix # type: ignore
import xgboost as xgb # type: ignore    
import os

app = Flask(__name__)
# Add proxy support for running behind nginx
app.wsgi_app = ProxyFix(app.wsgi_app, x_proto=1, x_host=1)

load_error = None
# Global variable to store the model
model = None 

# Label mappings (int -> label)
MODEL_NAME_MAP = {
    0: "Swift", 1: "Baleno", 2: "Ertiga", 3: "Dzire", 4: "Alto", 5: "S-Presso",
    6: "Celerio", 7: "IGNIS", 8: "Wagon R", 9: "Ciaz", 10: "Vitara", 11: "BREZZA",
    12: "Maruti XL6 ZETA", 13: "Ritz", 14: "Eeco", 15: "Grand", 16: "OMNI",
    17: "Maruti Zen Estilo", 18: "Maruti A Star"
}
TRANSMISSION_MAP = {0: "Manual", 1: "Automatic"}
FUEL_TYPE_MAP = {0: "Petrol", 1: "Diesel", 2: "Electric"}

# Helper to accept either numeric code or label string
def _to_code(mapping: dict, value: str):
    if value is None:
        raise KeyError("Missing value")
    value = value.strip()
    if value.isdigit():
        return int(value)
    # try to match label (case-insensitive)
    for k, v in mapping.items():
        if v.lower() == value.lower():
            return k
    # allow label with possible extra whitespace/case differences
    raise ValueError(f"Unknown value '{value}' for mapping.")

try:
    # Attempt to load the trained model
    model = xgb.Booster()
    model.load_model("xgb_model.json")
    if not hasattr(model, "predict"):
        raise TypeError("Loaded object is not a valid scikit-learn model.")
except FileNotFoundError:
    load_error = "Model file 'xgb_model.joblib' not found. Please train and save your model."
except Exception as e:
    load_error = f"Model load error: {str(e)}"

@app.route('/', defaults={'path': ''})
@app.route('/<path:path>')
def home(path):
    """Handles both the landing page and the main prediction view."""
    # Display the model error on the page if it failed to load
    model_status_text = load_error if model is None else None
    
    # Ensure user_input is always defined for the template (prevents Jinja UndefinedError)
    default_user_input = {}

    # Pass label maps to template so selects render nicely
    template_kwargs = {
        "model_status": model_status_text,
        "user_input": default_user_input,
        "model_name_map": MODEL_NAME_MAP,
        "transmission_map": TRANSMISSION_MAP,
        "fuel_type_map": FUEL_TYPE_MAP
    }

    # The 'path' check allows a clean URL for the main view
    if path == 'predict':
        template_kwargs["show_predictor"] = True
        return render_template('index.html', **template_kwargs)
    
    # Default landing page view
    template_kwargs["show_predictor"] = False
    return render_template('index.html', **template_kwargs)

@app.route('/predict', methods=['POST'])
def predict():
    """Handles the prediction request."""
    if model is None:
        return render_template('index.html', show_predictor=True, 
                               prediction_text=f'System Error: {load_error}', 
                               model_status=load_error,
                               user_input={},
                               model_name_map=MODEL_NAME_MAP,
                               transmission_map=TRANSMISSION_MAP,
                               fuel_type_map=FUEL_TYPE_MAP)

    try:
        # Read raw form values (may be numeric code or label)
        raw_model = request.form.get('model_name')
        raw_man_year = request.form.get('manufacturing_year')
        raw_engine = request.form.get('engine_capacity')
        raw_trans = request.form.get('transmission')
        raw_km = request.form.get('km_driven')
        raw_ownership = request.form.get('ownership')
        raw_fuel = request.form.get('fuel_type')
        raw_imp = request.form.get('imperfections')
        raw_repaint = request.form.get('repainted_parts')

        # Convert mapped fields to numeric codes
        model_code = _to_code(MODEL_NAME_MAP, raw_model)
        trans_code = _to_code(TRANSMISSION_MAP, raw_trans)
        fuel_code = _to_code(FUEL_TYPE_MAP, raw_fuel)

        input_data = {
            'Model Name': [int(model_code)],
            'Manufacturing_year': [int(raw_man_year)],
            'Engine capacity': [int(float(raw_engine))],
            'Transmission': [int(trans_code)],
            'KM driven': [int(raw_km)],
            'Ownership': [int(raw_ownership)],
            'Fuel type': [int(fuel_code)],
            'Imperfections': [int(raw_imp)],
            'Repainted Parts': [int(raw_repaint)]
        }

        # Convert to DataFrame
        input_df = pd.DataFrame(input_data)
        
        # xgboost.Booster.predict expects a DMatrix; sklearn-like XGBRegressor accepts DataFrame/array.
        if isinstance(model, xgb.Booster):
            dmat = xgb.DMatrix(input_df)
            prediction = model.predict(dmat)[0]
        else:
            prediction = model.predict(input_df)[0]
        
        # Ensure prediction is non-negative and format with commas
        formatted_price = f"{max(0, prediction):,.0f}" 
        
        return render_template('index.html', 
                               show_predictor=True, 
                               prediction_text=f'Estimated Price: ₹ {formatted_price}',
                               user_input=request.form,
                               model_name_map=MODEL_NAME_MAP,
                               transmission_map=TRANSMISSION_MAP,
                               fuel_type_map=FUEL_TYPE_MAP) # Pass back input for persistence

    except KeyError:
        return render_template('index.html', 
                               show_predictor=True, 
                               prediction_text='Missing form data. Please fill all fields.',
                               user_input=request.form if request.form else {},
                               model_name_map=MODEL_NAME_MAP,
                               transmission_map=TRANSMISSION_MAP,
                               fuel_type_map=FUEL_TYPE_MAP)
    except Exception as e:
        return render_template('index.html', 
                               show_predictor=True, 
                               prediction_text=f'Prediction failed. Error details: {str(e)}',
                               user_input=request.form if request.form else {},
                               model_name_map=MODEL_NAME_MAP,
                               transmission_map=TRANSMISSION_MAP,
                               fuel_type_map=FUEL_TYPE_MAP)

if __name__ == '__main__':
    # Production settings for EC2
    port = int(os.environ.get('PORT', 8080))
    app.run(host='0.0.0.0', port=port, debug=False)
