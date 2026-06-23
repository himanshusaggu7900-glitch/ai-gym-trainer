import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

##############################
# CSV DATASETS
##############################

GYM_CSV_PATH = os.path.join(BASE_DIR, "GYM.csv")
EXERCISE_CSV_PATH = os.path.join(BASE_DIR, "megaGymDataset.csv")

##############################
# IMAGE DATASET
##############################

POSTURE_DATASET_DIR = os.path.join(
    BASE_DIR,
    "posture_dataset"
)

##############################
# TRAINED MODELS
##############################

TRAINED_MODEL_DIR = os.path.join(
    BASE_DIR,
    "trained_models"
)

os.makedirs(TRAINED_MODEL_DIR, exist_ok=True)

##############################
# ML MODELS
##############################

SCHEDULE_MODEL_PATH = os.path.join(
    TRAINED_MODEL_DIR,
    "schedule_model.pkl"
)

MEAL_MODEL_PATH = os.path.join(
    TRAINED_MODEL_DIR,
    "meal_model.pkl"
)

EXERCISE_LIBRARY_PATH = os.path.join(
    TRAINED_MODEL_DIR,
    "exercise_library.pkl"
)

GYM_MODEL_CONFIG_PATH = os.path.join(
    TRAINED_MODEL_DIR,
    "gym_model_config.json"
)

##############################
# CNN IMAGE MODEL
##############################

EXERCISE_IMAGE_MODEL_PATH = os.path.join(
    TRAINED_MODEL_DIR,
    "exercise_image_model.keras"
)

EXERCISE_IMAGE_LABELS_PATH = os.path.join(
    TRAINED_MODEL_DIR,
    "exercise_labels.json"
)

TRAINING_HISTORY_PATH = os.path.join(
    TRAINED_MODEL_DIR,
    "training_history.json"
)