# age-group-classification

Computer vision project for classifying faces into age groups using a CNN model.

## Project Pipeline

1. Put raw images in `data/raw/<age_group>/`.
2. Extract faces:
   - `python src/face_detection.py`
3. Preprocess extracted faces:
   - `python src/preprocessing.py`
4. Train CNN model:
   - `python src/cnn_model.py --epochs 25`
5. Predict age group for a single image:
   - `python src/predict_age_group.py --image "path/to/image.jpg"`

## Expected Classes

The training script reads class folders from `data/processed/` automatically.
For your current dataset, expected labels are:

- `child`
- `teen`
- `adult`
- `old`

## Model Outputs

Training saves:

- `models/age_group_cnn.keras` (best model)
- `models/age_labels.json` (class index to label mapping)

## Dependencies

Install core dependencies:

- `pip install tensorflow opencv-python numpy`
