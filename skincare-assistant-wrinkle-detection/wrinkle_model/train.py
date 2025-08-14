# train.py

from wrinkle_model import (
    build_wrinkle_model,
    evaluate_model,
    load_regression_dataset,
    plot_training_history,
    train_model,
)

# Load datasets
train_ds = load_regression_dataset("data/train.csv")
val_ds = load_regression_dataset("data/val.csv")
test_ds = load_regression_dataset("data/test.csv")

# Build and train model
model = build_wrinkle_model()
model, history = train_model(model, train_ds, val_ds, epochs=10)

# Evaluate and plot
evaluate_model(model, test_ds)
plot_training_history(history)

# Save model
model.save("wrinkle_detector.h5")
