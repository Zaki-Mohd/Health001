import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt
import plotly.graph_objs as go
from plotly.subplots import make_subplots

# =================== 1. LOAD FITLIFE360 DATASET ===================
dataset_path = "health_fitness_dataset.csv"
df_train = pd.read_csv(dataset_path)

# Convert 'intensity' to numeric
df_train['intensity_num'] = df_train['intensity'].map({'Low': 1, 'Medium': 2, 'High': 3})

# One-hot encode activity_type
df_train = pd.get_dummies(df_train, columns=['activity_type'])

# Features and target
feature_cols = ['avg_heart_rate', 'duration_minutes', 'intensity_num']
feature_cols += [col for col in df_train.columns if col.startswith('activity_type_')]

X_train = df_train[feature_cols]
y_train = df_train['calories_burned']

# =================== 2. TRAIN CALORIES PREDICTION MODEL ===================
model = LinearRegression()
model.fit(X_train, y_train)
print("✅ Model trained on health fitness dataset.")

# =================== 3. DYNAMIC USER INPUT ===================
print("\nEnter your workout details below:")

user_inputs = []
while True:
    avg_hr = float(input("Average Heart Rate (bpm): "))
    duration = float(input("Duration (minutes): "))
    intensity = input("Intensity (Low / Medium / High): ").capitalize()
    activity_type = input("Activity Type (Run / Ride / Walk / Swim / Yoga / etc.): ").capitalize()
    distance = float(input("Distance (km): "))

    user_inputs.append({
        'avg_heart_rate': avg_hr,
        'duration_minutes': duration,
        'intensity_num': {'Low': 1, 'Medium': 2, 'High': 3}.get(intensity, 2),
        f'activity_type_{activity_type}': 1,
        'distance_km': distance
    })

    more = input("Add another activity? (y/n): ").lower()
    if more != 'y':
        break

# =================== 4. PREPARE INPUT DATAFRAME ===================
df_input = pd.DataFrame(user_inputs)

# Backup distance before aligning model columns
extra_cols = df_input[['distance_km']].copy()

# Align with training columns
df_model = df_input.copy()
for col in X_train.columns:
    if col not in df_model.columns:
        df_model[col] = 0
df_model = df_model[X_train.columns]

# =================== 5. PREDICT CALORIES ===================
df_input['predicted_calories'] = model.predict(df_model)

# Restore distance column
df_input['distance_km'] = extra_cols['distance_km']

# =================== 6. ADDITIONAL METRICS ===================
# a. Average speed (km/h)
df_input['avg_speed_kmh'] = df_input['distance_km'] / (df_input['duration_minutes'] / 60)

# b. HR zones
def hr_zone(hr):
    if hr < 120:
        return 'Fat-burning'
    elif hr < 150:
        return 'Cardio'
    else:
        return 'Peak'

df_input['hr_zone'] = df_input['avg_heart_rate'].apply(hr_zone)

# c. Overload
df_input['overload'] = df_input.apply(
    lambda row: True if row['avg_heart_rate'] > 160 and row['duration_minutes'] < 20 else False, axis=1
)

# d. HR anomaly detection
iso = IsolationForest(contamination=0.1, random_state=42)
df_input['hr_anomaly'] = iso.fit_predict(df_input[['avg_heart_rate']])
anomalies = df_input[df_input['hr_anomaly'] == -1]

# =================== 7. PRINT RESULTS ===================
for idx, row in df_input.iterrows():
    print(f"\nActivity {idx + 1}:")
    print(f"  HR={row['avg_heart_rate']:.1f}, Duration={row['duration_minutes']:.1f} min, Distance={row['distance_km']:.2f} km")
    print(f"  Predicted Calories={row['predicted_calories']:.2f}, Avg Speed={row['avg_speed_kmh']:.2f} km/h")
    print(f"  HR Zone={row['hr_zone']}")
    print(f"  Overload: {'⚠️ Yes' if row['overload'] else '✅ No'}")
    print(f"  HR Anomaly: {'⚠️ Possible arrhythmia risk' if row['hr_anomaly']==-1 else '✅ Normal'}")

print(f"\nTotal HR anomalies detected: {len(anomalies)}")

# =================== 8. VISUALIZE HEART RATE ===================
plt.figure(figsize=(10, 5))
plt.plot(df_input.index, df_input['avg_heart_rate'], label='HR')
plt.scatter(anomalies.index, anomalies['avg_heart_rate'], color='red', label='Anomaly')
plt.xlabel("Activity Index")
plt.ylabel("Average Heart Rate")
plt.title("Heart Rate Anomalies (Manual Input)")
plt.legend()
plt.show()

# =================== 9. FITNESS TREND ANALYSIS ===================
df_input['activity_index'] = range(1, len(df_input) + 1)
df_input['rolling_avg_speed'] = df_input['avg_speed_kmh'].rolling(window=5, min_periods=1).mean()

print("\n📊 Fitness Trend (rolling average):")
for idx, row in df_input.iterrows():
    trend = "Stable"
    if row['avg_speed_kmh'] > row['rolling_avg_speed']:
        trend = "Improving"
    elif row['avg_speed_kmh'] < row['rolling_avg_speed']:
        trend = "Declining"
    print(f"Activity {idx + 1}: Rolling Avg Speed={row['rolling_avg_speed']:.2f} km/h, Trend: {trend}")

# =================== 10. FITNESS SCORE ===================
df_input['fitness_score'] = (df_input['avg_speed_kmh'] / df_input['avg_heart_rate']) * 100
avg_score = df_input['fitness_score'].mean()

if avg_score > 1.0:
    status = "Fitness improving 👍"
elif avg_score > 0.7:
    status = "Fitness stable 🙂"
else:
    status = "Fitness needs attention ⚠️"

print(f"\n🏋️ Overall Fitness Score: {avg_score:.2f} -> {status}")

# =================== 11. INTERACTIVE DASHBOARD ===================
fig = make_subplots(
    rows=3, cols=1, shared_xaxes=True,
    subplot_titles=("Heart Rate & HR Zones", "Predicted Calories", "Average Speed")
)

# Heart Rate with zones
zone_colors = {'Fat-burning': 'green', 'Cardio': 'orange', 'Peak': 'red'}
for zone in df_input['hr_zone'].unique():
    zone_data = df_input[df_input['hr_zone'] == zone]
    fig.add_trace(
        go.Scatter(
            x=zone_data['activity_index'],
            y=zone_data['avg_heart_rate'],
            mode='markers+lines',
            name=f'HR Zone: {zone}',
            marker=dict(color=zone_colors[zone], size=10),
            text=[
                f"HR: {hr}<br>Duration: {dur:.1f} min<br>Calories: {cal:.2f}"
                for hr, dur, cal in zip(
                    zone_data['avg_heart_rate'], zone_data['duration_minutes'], zone_data['predicted_calories']
                )
            ],
            hoverinfo='text'
        ),
        row=1, col=1
    )

# Predicted calories
fig.add_trace(
    go.Bar(
        x=df_input['activity_index'],
        y=df_input['predicted_calories'],
        name='Predicted Calories',
        marker_color='orange',
        text=df_input['predicted_calories'].round(2),
        hoverinfo='text'
    ),
    row=2, col=1
)

# Average speed
fig.add_trace(
    go.Bar(
        x=df_input['activity_index'],
        y=df_input['avg_speed_kmh'],
        name='Average Speed km/h',
        marker_color='blue',
        text=df_input['avg_speed_kmh'].round(2),
        hoverinfo='text'
    ),
    row=3, col=1
)

fig.update_layout(
    height=900, width=1000,
    title_text="Dynamic Fitness Prediction Dashboard",
    showlegend=True
)

fig.show()
