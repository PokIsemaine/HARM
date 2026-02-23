from pathlib import Path
import time
from typing import Optional, Self

from loguru import logger
import numpy as np
from predict_model.feature_util.dataset import DataSet
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from onnxmltools import convert_xgboost
from onnxmltools.utils import save_model
from onnxmltools.convert.common.data_types import FloatTensorType
import onnxruntime as ort


class ONNXModel:
    def __init__(self, n_features: int, label_col, exclude_cols: Optional[list[str]] = None):
        self.n_features = n_features
        self.model: Optional[xgb.XGBRegressor] = None
        self.onnx_model = None
        self.ort_session: Optional[ort.InferenceSession] = None
        self.label_col = label_col
        self.exclude_cols = exclude_cols

    def train(self, dataset: DataSet):
        if dataset.data is None:
            dataset.load(feature_cols=None, label_col=self.label_col, exclude_cols=self.exclude_cols, skip_rows=0)
        self.X_train, self.X_val, self.y_train, self.y_val = dataset.train_test_split(test_size=0.2, random_state=42)

        y_train_log = np.log1p(self.y_train)
        y_val_log = np.log1p(self.y_val)

        # TODO: Optuna hyperparameter tuning for Q-error
        start_time = time.time()
        self.model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=50,
            learning_rate=0.1,
            objective="reg:squarederror",
            random_state=42,
            early_stopping_rounds=200,
            n_jobs=-1,
        )
        self.model.fit(self.X_train, y_train_log, eval_set=[(self.X_val, y_val_log)], verbose=True)
        training_time = time.time() - start_time
        print("============Training Summary============")
        print(f"Model training completed in {training_time:.2f} seconds.")
        self.evaluate()

    def export_to_onnx(self, onnx_path: Path):
        if self.model is None:
            raise RuntimeError("Model has not been trained yet. Please train the model before exporting to ONNX.")
        booster = self.model.get_booster()
        initial_types = [("input", FloatTensorType([None, self.n_features]))]
        self.onnx_model = convert_xgboost(booster, initial_types=initial_types)

        Path.mkdir(onnx_path.parent, exist_ok=True)
        save_model(self.onnx_model, str(onnx_path))
        print(f"ONNX model saved as {onnx_path}")

    def load_onnx_model(self, onnx_path: Path) -> Self:
        logger.info(f"Lazy Loading ONNX model from {onnx_path}")
        if not onnx_path.exists():
            raise FileNotFoundError(f"ONNX model file {onnx_path} does not exist.")
        self.onnx_path = onnx_path
        return self

    def predict(self, X) -> np.ndarray:
        if self.ort_session is None:
            if self.onnx_path is None:
                raise RuntimeError("ONNX model path is not set. Please load the model before predicting.")
            self.ort_session = ort.InferenceSession(str(self.onnx_path))
        X = np.array(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)  # Auto reshape for single sample
        onnx_inputs = {self.ort_session.get_inputs()[0].name: X}
        onnx_preds_log = self.ort_session.run(None, onnx_inputs)[0]
        onnx_preds = np.expm1(onnx_preds_log)
        return onnx_preds

    # TODO Cross-validation (k=5 or k=10)
    def evaluate(self):
        # Only take one sample for prediction to measure inference time
        # start_time = time.time()
        # test_sample = self.X_val[0:1]
        # _ = self.model.predict(test_sample)
        # inference_time = time.time() - start_time
        # logger.info(f"Single sample inference time: {inference_time * 1000:.2f} ms")

        y_pred_log = self.model.predict(self.X_val)
        y_pred = np.expm1(y_pred_log)

        mae = mean_absolute_error(self.y_val, y_pred)
        rmse = root_mean_squared_error(self.y_val, y_pred)
        r2 = r2_score(self.y_val, y_pred)

        logger.info("Evaluation Metrics:")
        logger.info(f" - MAE:  {mae:.4f}")
        logger.info(f" - RMSE: {rmse:.4f}")
        logger.info(f" - R²:   {r2:.4f}")

        if np.any(y_pred == 0):
            logger.warning("Warning: y_pred contains zero values, which may affect Q-error calculation.")
        if np.any(self.y_val == 0):
            logger.warning("Warning: y_val contains zero values, which may affect Q-error calculation.")
            zero_indices = np.where(self.y_val == 0)[0]
            logger.info(f"Indices where y_val == 0: {zero_indices}")
            logger.info(f"y_pred values at these indices: {y_pred[zero_indices]}")
            logger.info(f"y_val values at these indices: {self.y_val[zero_indices]}")

        # Calculate Q-error from y_pred and y_val, each row Q-error = max(y_pred / y_val, y_val / y_pred)
        q_error = np.maximum(y_pred / self.y_val, self.y_val / y_pred)
        # Print Q-error statistics
        q_error_p50 = np.percentile(q_error, 50)
        q_error_p90 = np.percentile(q_error, 90)
        q_error_p95 = np.percentile(q_error, 95)
        q_error_p99 = np.percentile(q_error, 99)
        q_error_mean = np.mean(q_error)
        logger.info("Q-error Statistics:")
        logger.info(f" - P50:  {q_error_p50:.4f}")
        logger.info(f" - P90:  {q_error_p90:.4f}")
        logger.info(f" - P95:  {q_error_p95:.4f}")
        logger.info(f" - P99:  {q_error_p99:.4f}")
        logger.info(f" - Mean: {q_error_mean:.4f}")

    def evaluate_dataset(self, eval_dataset: DataSet, save_results: Optional[Path] = None):
        if eval_dataset.data is None:
            eval_dataset.load(feature_cols=None, label_col=self.label_col, exclude_cols=self.exclude_cols, skip_rows=0)
        # eval_dataset is all test data, use all data directly
        X_val = eval_dataset.features
        y_val = eval_dataset.labels
        if X_val is None or y_val is None:
            raise ValueError("Evaluation dataset must have features and labels loaded.")

        y_pred = np.expm1(self.model.predict(X_val)) if self.model else self.predict(X_val)
        mae = mean_absolute_error(y_val, y_pred)
        rmse = root_mean_squared_error(y_val, y_pred)
        r2 = r2_score(y_val, y_pred)

        logger.info("Evaluation Metrics:")
        logger.info(f" - MAE:  {mae:.4f}")
        logger.info(f" - RMSE: {rmse:.4f}")
        logger.info(f" - R²:   {r2:.4f}")

        if np.any(y_pred == 0):
            logger.warning("Warning: y_pred contains zero values, which may affect Q-error calculation.")
        if np.any(y_val == 0):
            logger.warning("Warning: y_val contains zero values, which may affect Q-error calculation.")
            zero_indices = np.where(y_val == 0)[0]
            logger.info(f"Indices where y_val == 0: {zero_indices}")
            logger.info(f"y_pred values at these indices: {y_pred[zero_indices]}")
            logger.info(f"y_val values at these indices: {y_val[zero_indices]}")

        # Calculate Q-error from y_pred and y_val, each row Q-error = max(y_pred / y_val, y_val / y_pred)
        q_error = np.maximum(y_pred / y_val, y_val / y_pred)
        # Print Q-error statistics
        q_error_p50 = np.percentile(q_error, 50)
        q_error_p90 = np.percentile(q_error, 90)
        q_error_p95 = np.percentile(q_error, 95)
        q_error_p99 = np.percentile(q_error, 99)
        q_error_mean = np.mean(q_error)
        logger.info("Q-error Statistics:")
        logger.info(f" - P50:  {q_error_p50:.4f}")
        logger.info(f" - P90:  {q_error_p90:.4f}")
        logger.info(f" - P95:  {q_error_p95:.4f}")
        logger.info(f" - P99:  {q_error_p99:.4f}")
        logger.info(f" - Mean: {q_error_mean:.4f}")
        if save_results:
            import json

            with open(save_results, "a") as f:
                result = {
                    "dataset": eval_dataset.dataset_path.name,
                    "MAE": mae,
                    "RMSE": rmse,
                    "R2": r2,
                    "Q-error": {
                        "P50": q_error_p50,
                        "P90": q_error_p90,
                        "P95": q_error_p95,
                        "P99": q_error_p99,
                        "Mean": q_error_mean,
                    },
                }
                f.write(json.dumps(result) + "\n")
                logger.info(f"Evaluation results saved to {save_results}")
