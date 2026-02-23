from pathlib import Path
from loguru import logger
import pandas as pd
import numpy as np
from typing import Optional, Any, Self


class DataSet:
    def __init__(self, dataset_path: Path):
        """Initialize the dataset

        Args:
            dataset_path: Path to the CSV dataset
        """
        self.dataset_path = dataset_path
        self.data: Optional[pd.DataFrame] = None
        self.features: Optional[np.ndarray] = None
        self.labels: Optional[np.ndarray] = None

    def load(
        self,
        feature_cols: Optional[list[str]] = None,
        label_col: Optional[str] = None,
        exclude_cols: Optional[list[str]] = None,
        skip_rows: int = 0,
    ) -> Self:
        """Load CSV dataset and separate features and labels

        Args:
            feature_cols: List of column names to use as features, if None uses all columns except label column
            label_col: Label column name, if None assumes the last column is the label
            exclude_cols: List of column names to exclude
            skip_rows: Number of rows to skip (e.g., header rows)

        Returns:
            Self
        """
        import ast
        import json
        import glob

        # Check if input path is a file or directory
        if self.dataset_path.is_file():
            csv_files = [self.dataset_path]
        elif self.dataset_path.is_dir():
            # Get all CSV files in the directory
            csv_pattern = str(self.dataset_path / "*.csv")
            csv_files = [Path(f) for f in glob.glob(csv_pattern)]

            if not csv_files:
                raise ValueError(f"No CSV files found in directory {self.dataset_path}")

            logger.info(f"Found {len(csv_files)} CSV files: {[f.name for f in csv_files]}")
        else:
            raise ValueError(f"Path {self.dataset_path} is neither a file nor a directory")

        # Read and merge all CSV files
        dataframes = []
        for csv_file in csv_files:
            try:
                df = pd.read_csv(csv_file, skiprows=skip_rows)
                logger.info(f"Successfully read CSV file {csv_file.name}, containing {len(df)} rows of data")
                dataframes.append(df)
            except Exception as e:
                logger.warning(f"Cannot read CSV file {csv_file}: {e}")
                continue

        if not dataframes:
            raise IOError(f"Cannot read any CSV files")

        # Merge all dataframes
        self.data = pd.concat(dataframes, ignore_index=True)
        logger.info(f"Merged dataset contains {len(self.data)} rows of data")

        # Determine feature columns and label column
        if label_col is None and len(self.data.columns) > 0:
            logger.warning("No label column specified, using the last column as the label column")
            label_col = self.data.columns[-1]  # Default use last column as label

        # Check if label column exists
        if label_col not in self.data.columns:
            available_cols = ", ".join(f"'{col}'" for col in self.data.columns)
            raise ValueError(f"Specified label column '{label_col}' does not exist. Available columns: {available_cols}")

        if feature_cols is None:
            feature_cols = [col for col in self.data.columns if col != label_col]

        # Extract labels
        self.labels = np.asarray(self.data[label_col].values)

        # Process features - check if there are string arrays that need to be parsed
        processed_features = []

        for row_idx, row in self.data.iterrows():
            row_features = []
            for col in feature_cols:
                if exclude_cols and col in exclude_cols:
                    continue
                value = row[col]
                # Check if it's a string-formatted array
                if isinstance(value, str) and value.startswith("[") and value.endswith("]"):
                    try:
                        # Try to parse the string as a list
                        parsed_value = ast.literal_eval(value)
                        row_features.extend(parsed_value)  # Expand array elements
                    except (ValueError, SyntaxError):
                        try:
                            # Try parsing with JSON
                            parsed_value = json.loads(value)
                            row_features.extend(parsed_value)
                        except json.JSONDecodeError:
                            # If parsing fails, use the value as a single feature
                            logger.warning(f"Cannot parse value '{value}' in column '{col}', using default value 0")
                            row_features.append(float(0))  # Use default value
                else:
                    # Non-array format, add directly
                    row_features.append(float(value))
            processed_features.append(row_features)

        # Convert processed features to numpy array
        self.features = np.array(processed_features, dtype=float)

        return self

    def train_test_split(
        self, test_size: float = 0.2, random_state: Optional[int] = None, shuffle: bool = True
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Split dataset into training and testing sets

        Args:
            test_size: Proportion of test set, between 0 and 1
            random_state: Random seed for reproducibility

        Returns:
            Tuple of training features, test features, training labels, test labels
        """
        from sklearn.model_selection import train_test_split

        if self.features is None or self.labels is None or len(self.features) == 0:
            raise ValueError("Please call load() method to load data first")

        # shuffle parameter is used to shuffle data
        if shuffle:
            np.random.seed(random_state)
            indices = np.random.permutation(len(self.features))
            self.features = self.features[indices]
            self.labels = self.labels[indices]

        X_train, X_test, y_train, y_test = train_test_split(
            self.features, self.labels, test_size=test_size, random_state=random_state
        )

        return X_train, X_test, y_train, y_test

    def get_feature_names(self) -> list[str]:
        """Get feature name list"""
        if self.data is None:
            raise ValueError("Please call load() method to load data first")

        return list(self.data.columns[:-1])  # Exclude label column

    def get_labels(self) -> np.ndarray:
        """Get label array"""
        if self.labels is None:
            raise ValueError("Please call load() method to load data first")

        return self.labels

    def describe(self) -> dict[str, Any]:
        """Return basic statistics of the dataset"""
        if self.data is None:
            raise ValueError("Please call load() method to load data first")

        stats = {
            "rows": len(self.data),
            "columns": len(self.data.columns),
            "features": self.features.shape[1] if self.features is not None else 0,
            "missing_values": self.data.isna().sum().sum(),
            "statistics": self.data.describe().to_dict(),
        }

        return stats

    def sample(self, n: int) -> pd.DataFrame:
        """Randomly sample n rows of data

        Args:
            n: Number of rows to sample

        Returns:
            Sampled DataFrame
        """
        if self.data is None:
            raise ValueError("Please call load() method to load data first")

        return self.data.sample(n=n, random_state=42)

    def batch(self, batch_size: int):
        # Yield batches of data
        if self.features is None or self.labels is None:
            raise ValueError("Please call load() method to load data first")
        num_batches = len(self.features) // batch_size + (1 if len(self.features) % batch_size > 0 else 0)
        for i in range(num_batches):
            start = i * batch_size
            end = start + batch_size
            yield self.features[start:end], self.labels[start:end]
