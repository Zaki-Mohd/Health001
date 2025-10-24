
from flask import Flask, request, jsonify, send_from_directory
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import IsolationForest
import numpy as np

# Initialize Flask app
app = Flask(__name__, static_folder='static')

# =================== 1. LOAD AND PREPARE FITLIFE360 DATASET ===================
dataset_path = "health_fitness_dataset.csv"
df_train = pd.read_csv(dataset_path)

# Convert 'intensity' to numeric
df_train['intensity_num'] = df_train['intensity'].map({'Low': 1, 'Medium': 2, 'High': 3})

# One-hot encode activity_type
df_train = pd.get_dummies(df_train, columns=['activity_type'])

# Features and target for the model
feature_cols = ['avg_heart_rate', 'duration_minutes', 'intensity_num']
# Add all activity type columns from the training set
feature_cols += [col for col in df_train.columns if col.startswith('activity_type_')]

X_train = df_train[feature_cols]
y_train = df_train['calories_burned']


# =================== 2. TRAIN CALORIES PREDICTION MODEL ===================
model = LinearRegression()
model.fit(X_train, y_train)
print("✅ Model trained and ready.")


# =================== 3. FLASK ROUTES ===================

# Serve the main HTML file
@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')

# Serve static files (CSS, JS)
@app.route('/<path:path>')
def send_static(path):
    return send_from_directory(app.static_folder, path)

# Prediction endpoint
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        # Create DataFrame for a single prediction
        df_input = pd.DataFrame([data])

        # =================== 4. PREPARE INPUT DATAFRAME ===================

        # a. Process intensity
        df_input['intensity_num'] = df_input['intensity'].map({'Low': 1, 'Medium': 2, 'High': 3})

        # b. One-hot encode activity type
        activity_col = f"activity_type_{data['activity_type'].capitalize()}"
        
        # c. Align with training columns
        df_model = pd.DataFrame(columns=X_train.columns)
        df_model.loc[0] = 0 # Initialize with zeros
        
        for col in df_input.columns:
            if col in df_model.columns:
                df_model[col] = df_input[col].values
        
        if activity_col in df_model.columns:
            df_model[activity_col] = 1
        
        df_model = df_model.fillna(0)


        # =================== 5. PREDICT CALORIES ===================
        predicted_calories = model.predict(df_model[X_train.columns])[0]
        df_input['predicted_calories'] = predicted_calories

        # =================== 6. ADDITIONAL METRICS ===================
        df_input['avg_speed_kmh'] = df_input['distance_km'] / (df_input['duration_minutes'] / 60)

        def hr_zone(hr):
            if hr < 120: return 'Fat-burning'
            elif hr < 150: return 'Cardio'
            else: return 'Peak'
        df_input['hr_zone'] = df_input['avg_heart_rate'].apply(hr_zone)

        df_input['overload'] = df_input.apply(
            lambda row: True if row['avg_heart_rate'] > 160 and row['duration_minutes'] < 20 else False, axis=1
        )
        
        # Simple anomaly score (not a full-fledged detection for a single point)
        # A high score might indicate an unusual combination
        anomaly_score = (df_input['avg_heart_rate'] - X_train['avg_heart_rate'].mean()) / X_train['avg_heart_rate'].std()
        df_input['hr_anomaly'] = '⚠️ High' if np.abs(anomaly_score[0]) > 2 else '✅ Normal'
        
        # =================== 7. FITNESS SCORE ===================
        df_input['fitness_score'] = (df_input['avg_speed_kmh'] / df_input['avg_heart_rate']) * 100
        avg_score = df_input['fitness_score'].mean()
        
        if avg_score > 1.0: status = "Improving 👍"
        elif avg_score > 0.7: status = "Stable 🙂"
        else: status = "Needs Attention ⚠️"
        
        # =================== 8. COMPILE RESULTS ===================
        result = {
            'predicted_calories': round(df_input['predicted_calories'].iloc[0], 2),
            'avg_speed_kmh': round(df_input['avg_speed_kmh'].iloc[0], 2),
            'hr_zone': df_input['hr_zone'].iloc[0],
            'overload': '⚠️ Yes' if df_input['overload'].iloc[0] else '✅ No',
            'hr_anomaly': df_input['hr_anomaly'].iloc[0],
            'fitness_score': round(avg_score, 2),
            'fitness_status': status
        }

        return jsonify(result)

    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"error": "An error occurred during prediction."}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080)
