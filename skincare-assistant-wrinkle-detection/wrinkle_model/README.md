# Skincare Assistant — Wrinkle Detection & Tracking

This project is part of an AI-powered skincare assistant. It uses computer vision to detect wrinkle severity from facial images, and tracks wrinkle score history for each user in an SQLite database.

---

## Project Structure

```bash
wrinkle_model/
├── data/               # CSV files: train.csv, val.csv, test.csv
│   └───dataset_split   # Folder with Wrinkled / NoWrinkles subfolders
│       ├───test
│       ├───train
│       └───val
├── history_db.py       # SQLite database functions (insert/query user scores)
├── score_and_save.py   # Predict wrinkle score from an image and log it
├── train.py            # Train the regression model
├── wrinkle_detector.h5 # Trained MobileNetV2 model (saved after training)
├── wrinkle_history.db  # SQLite database (auto-created)
└── wrinkle_model.py    # Wrinkle detection model training + inference
```

## How to Get Started

### 1. Install Dependencies

You can use a virtual environment if you'd like:

```bash
pip install tensorflow pillow pandas matplotlib
```

This assumes Python 3.8+ and TensorFlow 2.x.

### 2. Train the Model (Optional)

To train a wrinkle score regression model:

```bash
python train.py
```

- Uses the MobileNetV2 base model.
- Expects CSVs in the `data/` directory (e.g. `train.csv`).
- Saves the model as `wrinkle_detector.h5`.

### 3. Predict Wrinkle Score and Save to DB

Use this to score a new image and log the result for a specific user:

```bash
python score_and_save.py user_001 test_images/your_face.jpg
```

This will:

- Load `wrinkle_detector.h5`
- Predict a wrinkle score (1–100)
- Save the score, image path, and timestamp to `wrinkle_history.db`

## What Gets Stored

Each time you score a new image, a record is added to the SQLite database:

| ID  | User ID  | Image Path             | Score | Timestamp           |
| --- | -------- | ---------------------- | ----- | ------------------- |
| 1   | user_001 | test_images/photo1.jpg | 63.5  | 2025-06-14T19:49:03 |

You can use this history later for chatbot progress tracking.

## Challenges Encountered

The key challenge in this project is the lack of publicly available datasets labeled with objective wrinkle severity scores. While many facial image datasets exist for tasks like age estimation or general skin condition classification, none offer consistent, fine-grained labels specifically tied to wrinkle severity on a continuous scale (1 - 100).

Recent research that I found, also recognize this gap:

- _Artificial Intelligence Predicts Fitzpatrick Skin Type, Pigmentation, Redness, and Wrinkle Severity From Color Photographs of the Face_ DOI: https://doi.org/10.1111/jocd.70050
- _A novel approach to the detection of facial wrinkles: Database, detection algorithm, and evaluation metrics_ DOI: https://doi.org/10.1016/j.compbiomed.2024.108431

Additionally, I found out that there are two standardized dermatological scales, which offer promising frameworks for future labeling:

- **Fitzpatrick Wrinkle Scale**: A 9-point visual-based scale used in dermatology for grading wrinkle depth.
- **Glogau Wrinkle Scale**: Classifies wrinkles into four categories based on age, severity, and sun damage.

These scoring systems could be adapted to create a more reliable and clinically meaningful labeling strategy. In future work, these could guide expert annotation of real images.
