import os

from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename

from services.diet_service import (
    predict_schedule_from_payload,
    predict_meal_from_payload
)

from services.exercise_service import (
    recommend_exercises,
    schedule_to_exercise_type
)

from services.posture_service import predict_exercise_from_image


app = Flask(__name__)
CORS(app)


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "running",
        "message": "AI Gym Trainer advanced backend is running",
        "availableEndpoints": [
            "/predict_schedule",
            "/predict_meal",
            "/recommend_exercises",
            "/predict_full_plan",
            "/predict_exercise_image",
            "/test",
            "/test_exercise_image"
        ]
    })


@app.route("/predict_schedule", methods=["POST"])
def predict_schedule_route():
    try:
        data = request.get_json(force=True)

        schedule = predict_schedule_from_payload(data)

        return jsonify({
            "exerciseSchedule": schedule
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500


@app.route("/predict_meal", methods=["POST"])
def predict_meal_route():
    try:
        data = request.get_json(force=True)

        result = predict_meal_from_payload(data)

        return jsonify(result)

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500


@app.route("/recommend_exercises", methods=["POST"])
def recommend_exercises_route():
    try:
        data = request.get_json(force=True)

        exercises = recommend_exercises(
            exercise_type=(
                data.get("type")
                or data.get("exerciseType")
                or data.get("workout_type")
                or data.get("workoutType")
            ),
            body_part=data.get("body_part") or data.get("bodyPart"),
            equipment=data.get("equipment"),
            level=data.get("level"),
            limit=data.get("limit", 8)
        )

        return jsonify({
            "count": len(exercises),
            "exercises": exercises
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500


@app.route("/predict_full_plan", methods=["POST"])
def predict_full_plan_route():
    try:
        data = request.get_json(force=True)

        meal_result = predict_meal_from_payload(data)

        exercise_schedule = meal_result["exerciseSchedule"]
        meal_plan = meal_result["mealPlan"]

        exercise_type = (
            data.get("type")
            or data.get("exerciseType")
            or data.get("workout_type")
            or data.get("workoutType")
        )

        if not exercise_type:
            exercise_type = schedule_to_exercise_type(exercise_schedule)

        exercises = recommend_exercises(
            exercise_type=exercise_type,
            body_part=data.get("body_part") or data.get("bodyPart"),
            equipment=data.get("equipment"),
            level=data.get("level", "Beginner"),
            limit=data.get("limit", 8)
        )

        return jsonify({
            "exerciseSchedule": exercise_schedule,
            "mealPlan": meal_plan,
            "exerciseTypeUsed": exercise_type,
            "recommendedExercises": exercises
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500


@app.route("/predict_exercise_image", methods=["POST"])
def predict_exercise_image_route():
    try:
        if "image" not in request.files:
            return jsonify({
                "success": False,
                "error": "Image file is required. Use form-data key: image"
            }), 400

        image_file = request.files["image"]

        if image_file.filename == "":
            return jsonify({
                "success": False,
                "error": "No image selected"
            }), 400

        upload_folder = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "temp_uploads"
        )

        os.makedirs(upload_folder, exist_ok=True)

        filename = secure_filename(image_file.filename)
        image_path = os.path.join(upload_folder, filename)

        image_file.save(image_path)

        result = predict_exercise_from_image(image_path)

        try:
            os.remove(image_path)
        except Exception:
            pass

        return jsonify(result)

    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route("/test", methods=["GET"])
def test_page():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>AI Gym Trainer Backend Test</title>
        <style>
            body {
                font-family: Arial, sans-serif;
                background: #111827;
                color: white;
                padding: 30px;
            }
            h1 {
                color: #38bdf8;
            }
            button {
                padding: 12px 18px;
                margin: 8px;
                border: none;
                border-radius: 8px;
                background: #2563eb;
                color: white;
                cursor: pointer;
                font-size: 15px;
            }
            button:hover {
                background: #1d4ed8;
            }
            pre {
                background: #020617;
                padding: 20px;
                border-radius: 10px;
                white-space: pre-wrap;
                margin-top: 20px;
                border: 1px solid #334155;
            }
        </style>
    </head>
    <body>
        <h1>AI Gym Trainer Backend Test Page</h1>

        <button onclick="testHome()">Test Home</button>
        <button onclick="testSchedule()">Test Schedule Prediction</button>
        <button onclick="testMeal()">Test Meal Prediction</button>
        <button onclick="testExercises()">Test Workout Recommendation</button>
        <button onclick="testFullPlan()">Test Full AI Plan</button>

        <pre id="output">Result will appear here...</pre>

        <script>
            const output = document.getElementById("output");

            function show(data) {
                output.textContent = JSON.stringify(data, null, 4);
            }

            async function testHome() {
                const res = await fetch("/");
                const data = await res.json();
                show(data);
            }

            async function testSchedule() {
                const payload = {
                    age: 25,
                    gender: "Male",
                    weight_kg: 82,
                    height_m: 1.75,
                    bmi: 26.8,
                    bmi_category: "Overweight",
                    goal: "fat_burn",
                    activity_level: "Moderate",
                    workout_type: "Cardio",
                    workout_frequency: 4,
                    experience_level: "Beginner",
                    diet_preference: "High Protein",
                    calories_burned: 600,
                    water_intake: 2.5
                };

                const res = await fetch("/predict_schedule", {
                    method: "POST",
                    headers: {
                        "Content-Type": "application/json"
                    },
                    body: JSON.stringify(payload)
                });

                const data = await res.json();
                show(data);
            }

            async function testMeal() {
                const payload = {
                    age: 25,
                    gender: "Male",
                    weight_kg: 82,
                    height_m: 1.75,
                    bmi: 26.8,
                    bmi_category: "Overweight",
                    goal: "fat_burn",
                    activity_level: "Moderate",
                    workout_type: "Cardio",
                    workout_frequency: 4,
                    experience_level: "Beginner",
                    diet_preference: "High Protein",
                    calories_burned: 600,
                    water_intake: 2.5
                };

                const res = await fetch("/predict_meal", {
                    method: "POST",
                    headers: {
                        "Content-Type": "application/json"
                    },
                    body: JSON.stringify(payload)
                });

                const data = await res.json();
                show(data);
            }

            async function testExercises() {
                const payload = {
                    type: "Strength",
                    body_part: "Chest",
                    equipment: "Dumbbell",
                    level: "Beginner",
                    limit: 5
                };

                const res = await fetch("/recommend_exercises", {
                    method: "POST",
                    headers: {
                        "Content-Type": "application/json"
                    },
                    body: JSON.stringify(payload)
                });

                const data = await res.json();
                show(data);
            }

            async function testFullPlan() {
                const payload = {
                    age: 25,
                    gender: "Male",
                    weight_kg: 82,
                    height_m: 1.75,
                    bmi: 26.8,
                    bmi_category: "Overweight",
                    goal: "fat_burn",
                    activity_level: "Moderate",
                    workout_type: "Cardio",
                    workout_frequency: 4,
                    experience_level: "Beginner",
                    diet_preference: "High Protein",
                    calories_burned: 600,
                    water_intake: 2.5,
                    body_part: "Chest",
                    equipment: "Dumbbell",
                    level: "Beginner",
                    limit: 5
                };

                const res = await fetch("/predict_full_plan", {
                    method: "POST",
                    headers: {
                        "Content-Type": "application/json"
                    },
                    body: JSON.stringify(payload)
                });

                const data = await res.json();
                show(data);
            }
        </script>
    </body>
    </html>
    """


@app.route("/test_exercise_image", methods=["GET"])
def test_exercise_image_page():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>AI Gym Trainer - Exercise Image Test</title>
        <style>
            body {
                background: #111827;
                color: white;
                font-family: Arial, sans-serif;
                padding: 30px;
            }
            h1 {
                color: #38bdf8;
            }
            input {
                margin: 15px 0;
                padding: 10px;
                background: white;
                color: black;
                border-radius: 8px;
            }
            button {
                padding: 12px 18px;
                background: #2563eb;
                color: white;
                border: none;
                border-radius: 8px;
                cursor: pointer;
                font-size: 15px;
            }
            button:hover {
                background: #1d4ed8;
            }
            pre {
                background: #020617;
                padding: 20px;
                border-radius: 10px;
                border: 1px solid #334155;
                margin-top: 20px;
                white-space: pre-wrap;
            }
        </style>
    </head>
    <body>
        <h1>AI Gym Trainer - Exercise Image Detection</h1>

        <p>Select an exercise image and click Predict.</p>

        <input type="file" id="imageInput" accept="image/*">
        <br>
        <button onclick="uploadImage()">Predict Exercise</button>

        <pre id="output">Result will appear here...</pre>

        <script>
            async function uploadImage() {
                const input = document.getElementById("imageInput");
                const output = document.getElementById("output");

                if (!input.files[0]) {
                    output.textContent = "Please select an image first.";
                    return;
                }

                output.textContent = "Predicting...";

                const formData = new FormData();
                formData.append("image", input.files[0]);

                try {
                    const res = await fetch("/predict_exercise_image", {
                        method: "POST",
                        body: formData
                    });

                    const data = await res.json();
                    output.textContent = JSON.stringify(data, null, 4);
                } catch (error) {
                    output.textContent = "Error: " + error;
                }
            }
        </script>
    </body>
    </html>
    """


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)