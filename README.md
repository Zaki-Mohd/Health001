# Health & Fitness AI

This project is a Flask-based web application that provides personalized fitness insights. It uses a machine learning model to predict calories burned and calculates various other metrics to help users track their fitness progress.

## Features

*   **Calorie Prediction:** Predicts the number of calories burned during a workout based on activity type, duration, and heart rate.
*   **Fitness Metrics:** Calculates additional metrics like average speed, heart rate zone, and a comprehensive fitness score.
*   **Anomaly Detection:** Identifies unusual heart rate patterns that might indicate overexertion or other issues.
*   **Web-Based UI:** A simple and intuitive web interface to input data and view results.

![Web UI](https://res.cloudinary.com/dihvty4sl/image/upload/v1761315455/Screenshot_2025-10-24_194130_nww8x2.png)
![Web UI](https://res.cloudinary.com/dihvty4sl/image/upload/v1761315437/Screenshot_2025-10-24_194146_ym05jy.png)


## Getting Started

### Prerequisites

*   Python 3.x
*   Flask
*   Pandas
*   Scikit-learn

### Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/Zaki-Mohd/CardioMind.git
    ```
2.  Install the required dependencies:
    ```bash
    pip install Flask pandas scikit-learn
    ```

### Running the Application

1.  Start the Flask server:
    ```bash
    python main.py
    ```
2.  Open your web browser and navigate to `http://localhost:8080` to access the application.

## API Endpoint

### `POST /predict`

This endpoint accepts a JSON object with the following properties:

*   `activity_type` (string): The type of activity (e.g., "Running", "Cycling", "Swimming").
*   `duration_minutes` (number): The duration of the workout in minutes.
*   `avg_heart_rate` (number): The average heart rate during the workout.
*   `distance_km` (number): The distance covered in kilometers.
*   `intensity` (string): The intensity of the workout ("Low", "Medium", or "High").

The endpoint returns a JSON object with the predicted calories burned and other calculated metrics.

## Model and Dataset

The machine learning model is a linear regression model trained on the `health_fitness_dataset.csv` dataset. This dataset contains information about various workouts, including activity type, duration, heart rate, and calories burned.

The model is trained to predict the number of calories burned based on the input features. The training process is handled in the `main.py` script.