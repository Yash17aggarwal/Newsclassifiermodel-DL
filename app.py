import os
import io
import base64
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from flask import Flask, request, render_template

# --- Configuration and Model Loading ---

VALID_MAKES = ['ACURA', 'ALFA ROMEO', 'ASTON MARTIN', 'AUDI', 'BENTLEY', 'BMW', 'BUICK', 
               'CADILLAC', 'CHEVROLET', 'CHRYSLER', 'DODGE', 'FIAT', 'FORD', 'GENESIS', 
               'GMC', 'HONDA', 'HYUNDAI', 'INFINITI', 'JAGUAR', 'JEEP', 'KIA', 'LAMBORGHINI', 
               'LAND ROVER', 'LEXUS', 'LINCOLN', 'MASERATI', 'MAZDA', 'MERCEDES-BENZ', 'MINI', 
               'MITSUBISHI', 'NISSAN', 'PORSCHE', 'RAM', 'ROLLS-ROYCE', 'SCION', 'SMART', 'SRT', 
               'SUBARU', 'TOYOTA', 'VOLKSWAGEN', 'VOLVO']
VALID_FUEL_TYPES = ['X', 'Z', 'D', 'E', 'N']  # Z=Premium, X=Regular, D=Diesel, E=Ethanol, N=Natural Gas
VALID_VEHICLE_CLASSES = ['COMPACT', 'SUV - SMALL', 'MID-SIZE', 'TWO-SEATER', 'MINICOMPACT', 
                         'SUBCOMPACT', 'FULL-SIZE', 'STATION WAGON - SMALL', 'SUV - STANDARD', 
                         'VAN - CARGO', 'VAN - PASSENGER', 'PICKUP TRUCK - STANDARD', 'MINIVAN', 
                         'SPECIAL PURPOSE VEHICLE', 'STATION WAGON - MID-SIZE', 'PICKUP TRUCK - SMALL']
VALID_TRANSMISSIONS = ['AS5', 'M6', 'AV7', 'AS6', 'AM6', 'A6', 'AM7', 'AV', 'AS8', 'A8', 
                       'M5', 'A4', 'A5', 'AV6', 'A7', 'AS7', 'A9', 'M7', 'AV8', 'AS9', 'AS10', 
                       'A10', 'AV1', 'AS4', 'AV10']  # A=Auto, M=Manual, AV=Variable, AS=Auto Shift, AM=Auto Manual

app = Flask(__name__)
MODEL = None

try:
    model_path = os.path.join(os.path.dirname(__file__), "emission_model.pkl")
    MODEL = joblib.load(model_path)
    print("Model loaded successfully.")
except FileNotFoundError:
    print("FATAL ERROR: 'emission_model.pkl' not found.")
except Exception as e:
    print(f"FATAL ERROR: Could not load model. Details: {e}")

# --- Helper Functions ---

def create_car_df(form_data, prefix=''):
    """Creates a DataFrame for a single car from form data."""
    try:
        car_data = {
            'Make': [form_data.get(f"make{prefix}")],
            'Model': [form_data.get(f"model{prefix}")],
            'Vehicle Class': [form_data.get(f"vehicle_class{prefix}")],
            'Engine Size(L)': [float(form_data.get(f"engine_size{prefix}", 0))],
            'Cylinders': [int(form_data.get(f"cylinders{prefix}", 0))],
            'Transmission': [form_data.get(f"transmission{prefix}")],
            'Fuel Type': [form_data.get(f"fuel_type{prefix}")],
            'Fuel Consumption City (L/100 km)': [float(form_data.get(f"fuel_city{prefix}", 0))],
            'Fuel Consumption Hwy (L/100 km)': [float(form_data.get(f"fuel_hwy{prefix}", 0))],
            'Fuel Consumption Comb (L/100 km)': [float(form_data.get(f"fuel_comb{prefix}", 0))],
            'Fuel Consumption Comb (mpg)': [int(form_data.get(f"fuel_comb_mpg{prefix}", 0))]
        }
        return pd.DataFrame(car_data), None
    except (ValueError, TypeError) as e:
        return None, f"Invalid input detected. Please ensure all fields are filled correctly. Error: {e}"

def plot_comparison(predictions, nameA, nameB):
    """Generates a base64-encoded plot for comparison."""
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar([nameA, nameB], predictions, color=['#007bff', '#28a745'])
    ax.set_ylabel('Predicted CO₂ Emissions (g/km)')
    ax.set_title('CO₂ Emission Comparison')
    ax.bar_label(bars, fmt='%.2f')
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode('utf-8')

# --- Flask Routes ---

@app.route('/')
def index():
    return render_template('index.html',
                           valid_makes=VALID_MAKES,
                           valid_fuel_types=VALID_FUEL_TYPES,
                           valid_vehicle_classes=VALID_VEHICLE_CLASSES,
                           valid_transmissions=VALID_TRANSMISSIONS)

@app.route('/predict', methods=['POST'])
def predict():
    if not MODEL:
        return render_template('index.html', error="Model is not loaded.")
    
    car_df, error = create_car_df(request.form)
    if error:
        return render_template('index.html', error=error)
    
    try:
        prediction = MODEL.predict(car_df)[0]
        result = f"Predicted CO₂ Emission: {prediction:.2f} g/km"
        return render_template('index.html',
                               prediction_result=result,
                               valid_makes=VALID_MAKES,
                               valid_fuel_types=VALID_FUEL_TYPES,
                               valid_vehicle_classes=VALID_VEHICLE_CLASSES,
                               valid_transmissions=VALID_TRANSMISSIONS)
    except Exception as e:
        return render_template('index.html', error=f"Prediction failed. Details: {e}")

@app.route('/compare', methods=['POST'])
def compare():
    if not MODEL:
        return render_template('index.html', error="Model is not loaded.")
    
    car_a_df, error_a = create_car_df(request.form, prefix='A')
    car_b_df, error_b = create_car_df(request.form, prefix='B')
    
    if error_a or error_b:
        error = error_a or error_b
        return render_template('index.html', error=error)
    
    cars_df = pd.concat([car_a_df, car_b_df], ignore_index=True)
    
    try:
        preds = MODEL.predict(cars_df)
        car_A_name = f"{request.form.get('makeA')} {request.form.get('modelA')}"
        car_B_name = f"{request.form.get('makeB')} {request.form.get('modelB')}"
        
        plot_base64 = plot_comparison(preds, car_A_name, car_B_name)
        comparison_results = {
            "carA": f"{car_A_name} → {preds[0]:.2f} g/km",
            "carB": f"{car_B_name} → {preds[1]:.2f} g/km",
            "plot": plot_base64
        }
        
        return render_template('index.html',
                               comparison_results=comparison_results,
                               valid_makes=VALID_MAKES,
                               valid_fuel_types=VALID_FUEL_TYPES,
                               valid_vehicle_classes=VALID_VEHICLE_CLASSES,
                               valid_transmissions=VALID_TRANSMISSIONS)
    except Exception as e:
        return render_template('index.html', error=f"Comparison failed. Details: {e}")

if __name__ == '__main__':
    app.run(debug=True)
