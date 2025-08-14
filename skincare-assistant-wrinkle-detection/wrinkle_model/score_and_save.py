# score_and_save.py

import sys

from history_db import get_user_scores, init_db, insert_score
from tensorflow.keras.models import load_model

from wrinkle_model import predict_score


def main(user_id, image_path):
    # Step 1: Load model
    model = load_model("wrinkle_detector.h5")

    # Step 2: Score the image
    score = predict_score(model, image_path)
    print(f"Predicted wrinkle score: {score}")

    # Step 3: Save to SQLite
    init_db()  # Safe to call multiple times
    insert_score(user_id, image_path, score)
    print(f"Score saved to database for user '{user_id}'.")

    # Optional: print history
    history = get_user_scores(user_id)
    print(f"\nWrinkle Score History for {user_id}:")
    for timestamp, s in history:
        print(f"{timestamp}: {s}")


if __name__ == "__main__":
    # Example usage: python score_and_save.py user123 image.jpg
    if len(sys.argv) != 3:
        print("Usage: python score_and_save.py <user_id> <image_path>")
    else:
        user_id = sys.argv[1]
        image_path = sys.argv[2]
        main(user_id, image_path)
