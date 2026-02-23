from datetime import datetime
import os
from pathlib import Path
import sys

import click

sys.path.append(str(Path(__file__).parent.parent))

from typing import Optional
from loguru import logger

from predict_model.feature_util.feature_builder import StageRuntimeFeatureBuilder, OpCardFeatureBuilder
from predict_model.feature_util.train_data_parser import TrainDataParser
from predict_model.models.card_model import OpCardModel
from predict_model.feature_util.dataset import DataSet
from predict_model.models.stage_runtime_model import StageRuntimeModel
from predict_model.word2vec.tokenizer import OperatorTokenizer
from predict_model.word2vec.word2vec import Word2VecModule

dataset_dir_env = os.getenv("DATASET_DIR")
if dataset_dir_env is None:
    logger.error("Environment variable DATASET_DIR is not set. Please set it to the path of your dataset directory.")
    raise ValueError("DATASET_DIR environment variable is not set.")
dataset_dir_path = Path(dataset_dir_env)
stage_runtime_dataset_dir = dataset_dir_path / "stage_runtime_dataset"
op_card_dataset_dir = dataset_dir_path / "op_card_dataset"


model_dir_env = os.getenv("MODEL_DIR")
if model_dir_env is None:
    logger.error("Environment variable MODEL_DIR is not set. Please set it to the path of your model directory.")
    raise ValueError("MODEL_DIR environment variable is not set.")
model_dir_path = Path(model_dir_env)

serverless_ballista_dir_env = os.getenv("SERVERLESS_BALLISTA_DIR")
if serverless_ballista_dir_env is None:
    logger.error(
        "Environment variable SERVERLESS_BALLISTA_DIR is not set. Please set it to the path of your serverless-ballista directory."
    )
    raise ValueError("SERVERLESS_BALLISTA_DIR environment variable is not set.")
train_data_dir = Path(serverless_ballista_dir_env) / "train_data"


def dataset_load(dataset_path: Path, label_col: str, exclude_cols: Optional[list[str]]) -> Optional[DataSet]:
    if not dataset_path.exists():
        logger.error(f"Dataset file {dataset_path} does not exist.")
        return None
    return DataSet(dataset_path).load(label_col=label_col, exclude_cols=exclude_cols)


def generate_stage_runtime_dataset(for_train: bool = True):
    word2vec_model_path = model_dir_path / "word2vec.model"
    tokenizer_path = model_dir_path / "word2vec_tokenizer.json"
    op_card_model_path = model_dir_path / "op_card.onnx"
    if for_train:
        TrainDataParser(train_data_dir).parse_all_jobs().gen_stage_runtime_dataset(
            stage_runtime_dataset_dir,
            StageRuntimeFeatureBuilder(),
            OpCardFeatureBuilder(word2vec_model_path=word2vec_model_path, tokenizer_path=tokenizer_path),
            op_card_model=None,
            for_train=for_train,
            feedback=False,
        )
    else:
        # Generate datasets with and without feedback
        TrainDataParser(train_data_dir).parse_all_jobs().gen_stage_runtime_dataset(
            stage_runtime_dataset_dir,
            StageRuntimeFeatureBuilder(),
            OpCardFeatureBuilder(word2vec_model_path=word2vec_model_path, tokenizer_path=tokenizer_path),
            OpCardModel().load_onnx_model(op_card_model_path),
            for_train=for_train,
            feedback=True,
        )
        TrainDataParser(train_data_dir).parse_all_jobs().gen_stage_runtime_dataset(
            stage_runtime_dataset_dir,
            StageRuntimeFeatureBuilder(),
            OpCardFeatureBuilder(word2vec_model_path=word2vec_model_path, tokenizer_path=tokenizer_path),
            OpCardModel().load_onnx_model(op_card_model_path),
            for_train=for_train,
            feedback=False,
        )


def generate_op_card_dataset(for_train: bool = True):
    word2vec_model_path = model_dir_path / "word2vec.model"
    tokenizer_path = model_dir_path / "word2vec_tokenizer.json"
    op_card_model_path = model_dir_path / "op_card.onnx"
    if for_train:
        TrainDataParser(train_data_dir).parse_all_jobs().gen_op_card_dataset(
            op_card_dataset_dir,
            OpCardFeatureBuilder(word2vec_model_path=word2vec_model_path, tokenizer_path=tokenizer_path),
            OpCardModel().load_onnx_model(op_card_model_path) if not for_train else None,
            for_train=for_train,
            feedback=False,
        )
    else:
        # Generate datasets with and without feedback
        TrainDataParser(train_data_dir).parse_all_jobs().gen_op_card_dataset(
            op_card_dataset_dir,
            OpCardFeatureBuilder(word2vec_model_path=word2vec_model_path, tokenizer_path=tokenizer_path),
            OpCardModel().load_onnx_model(op_card_model_path) if not for_train else None,
            for_train=for_train,
            feedback=True,
        )
        TrainDataParser(train_data_dir).parse_all_jobs().gen_op_card_dataset(
            op_card_dataset_dir,
            OpCardFeatureBuilder(word2vec_model_path=word2vec_model_path, tokenizer_path=tokenizer_path),
            OpCardModel().load_onnx_model(op_card_model_path) if not for_train else None,
            for_train=for_train,
            feedback=False,
        )


def generate_word2vec_dataset() -> Optional[Path]:
    if dataset_dir_path is None:
        logger.error("Environment variable DATASET_DIR is not set.")
        return None
    dataset_file_path = dataset_dir_path / "word2vec_dataset"
    TrainDataParser(train_data_dir).parse_all_jobs().gen_word2vec_dataset(dataset_file_path)
    return dataset_file_path


def train_stage_runtime_model(dataset_name: str, onnx_model_name: str = "stage_runtime_model") -> StageRuntimeModel:
    """
    Train StageRuntimeModel and export to ONNX model.
    """
    logger.info("Starting training of StageRuntimeModel...")
    if dataset_dir_path is None:
        logger.error("Environment variable DATASET_DIR is not set.")
        raise ValueError("Dataset directory path is not set.")
    dataset_path = stage_runtime_dataset_dir / f"{dataset_name}.csv"
    dataset = dataset_load(dataset_path=dataset_path, label_col="stage_runtime", exclude_cols=[])
    if dataset is None:
        logger.error("Failed to load dataset. Exiting training.")
        raise ValueError("Dataset loading failed.")
    if model_dir_path is None:
        logger.error("Environment variable MODEL_DIR is not set.")
        raise ValueError("Model directory path is not set.")
    onnx_model_path = model_dir_path / f"{onnx_model_name}.onnx"

    model = StageRuntimeModel()

    logger.info("Training StagePredictModel with dataset...")

    model.train(dataset)

    logger.info("Exporting StagePredictModel to ONNX format...")
    model.export_to_onnx(onnx_path=onnx_model_path)

    logger.info("StagePredictModel training and export completed.")
    return model


def train_op_card_model(label_col: str, dataset_name: str, onnx_model_name: str = "op_card_model") -> OpCardModel:
    """
    Train OpCardModel and export to ONNX model.
    """
    logger.info("Starting training of OpCardModel...")
    if dataset_dir_path is None:
        logger.error("Environment variable DATASET_DIR is not set.")
        raise ValueError("Dataset directory path is not set.")
    dataset_path = op_card_dataset_dir / f"{dataset_name}.csv"
    dataset = dataset_load(dataset_path=dataset_path, label_col="output_rows", exclude_cols=["output_bytes"])
    if dataset is None:
        logger.error("Failed to load dataset. Exiting training.")
        raise ValueError("Dataset loading failed.")

    op_card_model = OpCardModel(label_col=label_col)
    logger.info("Training OpCardModel with dataset...")
    op_card_model.train(dataset)

    logger.info("Exporting OpCardModel to ONNX format...")
    if model_dir_path is None:
        logger.error("Environment variable MODEL_DIR is not set.")
        raise ValueError("Model directory path is not set.")
    op_card_model.export_to_onnx(onnx_path=model_dir_path / f"{onnx_model_name}.onnx")

    return op_card_model


def train_tokenizer(
    dataset_name: str = "tokenizer_dataset", tokenizer_name: str = "word2vec_tokenizer"
) -> OperatorTokenizer:
    """
    Train Tokenizer model.
    """
    logger.info("Starting training of OperatorTokenizer...")
    if dataset_dir_path is None:
        logger.error("Environment variable DATASET_DIR is not set.")
        raise ValueError("Dataset directory path is not set.")
    tokenizer_dataset_path = dataset_dir_path / f"{dataset_name}"
    tokenizer = OperatorTokenizer().train_tokenizer(files=[tokenizer_dataset_path.as_posix()])

    if model_dir_path is None:
        logger.error("Environment variable MODEL_DIR is not set.")
        raise ValueError("Model directory path is not set.")

    save_path = model_dir_path / f"{tokenizer_name}.json"
    tokenizer.save_tokenizer(save_path.as_posix())

    logger.info("OperatorTokenizer training completed.")
    return tokenizer


def train_word2vec_model(
    dataset_name: str = "tokenizer_dataset", model_name: str = "word2vec.model"
) -> OperatorTokenizer:
    """
    Train Word2Vec model.
    """
    logger.info("Starting training of Word2Vec model...")
    if dataset_dir_path is None:
        logger.error("Environment variable DATASET_DIR is not set.")
        raise ValueError("Dataset directory path is not set.")
    tokenizer_dataset_path = dataset_dir_path / f"{dataset_name}"

    tokenizer = OperatorTokenizer().train_tokenizer(files=[tokenizer_dataset_path.as_posix()])

    if model_dir_path is None:
        logger.error("Environment variable MODEL_DIR is not set.")
        raise ValueError("Model directory path is not set.")

    save_path = model_dir_path / f"{model_name}"
    tokenizer.save_tokenizer(save_path.as_posix())

    logger.info("Word2Vec model training completed.")
    return tokenizer


def eval_stage_runtime_model(dataset_name: str, onnx_model_name: str = "stage_runtime", merge_datasets: bool = False):
    """
    Evaluate StageRuntimeModel.
    """
    logger.info("Starting evaluation of StageRuntimeModel...")

    if model_dir_path is None:
        logger.error("Environment variable MODEL_DIR is not set.")
        raise ValueError("Model directory path is not set.")

    onnx_model_path = model_dir_path / f"{onnx_model_name}.onnx"
    model = StageRuntimeModel()
    model.load_onnx_model(onnx_path=onnx_model_path)

    def evaluate_and_save(dataset_path, result_file):
        dataset = dataset_load(dataset_path=dataset_path, label_col="stage_runtime", exclude_cols=[])
        if dataset is None:
            logger.error(f"Failed to load dataset from {dataset_path}. Skipping.")
            return
        logger.info(f"Evaluating StageRuntimeModel with dataset: {dataset_path}")
        model.evaluate_dataset(dataset, save_results=result_file)
        logger.info(f"Evaluation completed. Results saved to {result_file}")

    if merge_datasets:
        dataset_path = stage_runtime_dataset_dir / dataset_name
        result_file = (dataset_path if dataset_path.is_dir() else dataset_path.parent) / "merge_eval_results.jsonl"
        evaluate_and_save(dataset_path, result_file)
    else:
        dataset_dir = stage_runtime_dataset_dir / dataset_name
        if not dataset_dir.exists() or not dataset_dir.is_dir():
            logger.error(f"Dataset directory {dataset_dir} does not exist or is not a directory.")
            raise ValueError("Invalid dataset directory.")
        for csv_file in sorted(dataset_dir.glob("*.csv"), key=lambda x: x.name):
            result_file = csv_file.parent / "eval_results.jsonl"
            evaluate_and_save(csv_file, result_file)


def eval_op_card_model(dataset_name: str, onnx_model_name: str = "op_card", merge_datasets: bool = False):
    """
    Evaluate OpCardModel.
    """
    logger.info("Starting evaluation of OpCardModel...")

    if model_dir_path is None:
        logger.error("Environment variable MODEL_DIR is not set.")
        raise ValueError("Model directory path is not set.")

    onnx_model_path = model_dir_path / f"{onnx_model_name}.onnx"
    model = OpCardModel(label_col="output_rows")
    model.load_onnx_model(onnx_path=onnx_model_path)

    def evaluate_and_save(dataset_path, result_file):
        dataset = dataset_load(dataset_path=dataset_path, label_col="output_rows", exclude_cols=["output_bytes"])
        if dataset is None:
            logger.error(f"Failed to load dataset from {dataset_path}. Skipping.")
            return
        logger.info(f"Evaluating OpCardModel with dataset: {dataset_path}")
        model.evaluate_dataset(dataset, save_results=result_file)
        logger.info(f"Evaluation completed. Results saved to {result_file}")

    if merge_datasets:
        dataset_path = op_card_dataset_dir / dataset_name
        result_file = (dataset_path if dataset_path.is_dir() else dataset_path.parent) / "merge_eval_results.jsonl"
        evaluate_and_save(dataset_path, result_file)
    else:
        dataset_dir = op_card_dataset_dir / dataset_name
        if not dataset_dir.exists() or not dataset_dir.is_dir():
            logger.error(f"Dataset directory {dataset_dir} does not exist or is not a directory.")
            raise ValueError("Invalid dataset directory.")
        for csv_file in sorted(dataset_dir.glob("*.csv"), key=lambda x: x.name):
            result_file = csv_file.parent / "eval_results.jsonl"
            evaluate_and_save(csv_file, result_file)


def run_stage_runtime():
    generate_stage_runtime_dataset(for_train=True)
    stage_runtime_model = train_stage_runtime_model(
        dataset_name="stage_runtime_training", onnx_model_name="stage_runtime"
    )
    stage_runtime_model.evaluate()


def run_op_card():
    generate_op_card_dataset(for_train=True)
    op_card_model = train_op_card_model(
        label_col="output_rows", dataset_name="op_card_training", onnx_model_name="op_card"
    )
    op_card_model.evaluate()


def run_word2vec():
    dataset_file_path = generate_word2vec_dataset()
    tokenizer = train_tokenizer(dataset_name="word2vec_dataset", tokenizer_name="word2vec_tokenizer")
    word2vec_model = Word2VecModule()
    word2vec_model.tokenizer = tokenizer
    if model_dir_path is None:
        logger.error("Environment variable MODEL_DIR is not set.")
        return
    word2vec_model.train_word2vec(dataset_file_path=dataset_file_path).save_word2vec(model_dir_path / "word2vec.model")


def run_stage_runtime_pipeline():
    """Complete stage_runtime model pipeline: dataset generation -> training -> evaluation"""
    logger.info("Starting stage_runtime pipeline...")

    # 1. Generate dataset
    logger.info("Step 1: Generating stage_runtime dataset...")
    generate_stage_runtime_dataset()

    # 2. Train model
    logger.info("Step 2: Training stage_runtime model...")
    model = train_stage_runtime_model(dataset_name="stage_runtime_dataset", onnx_model_name="stage_runtime")

    # 3. Evaluate model
    logger.info("Step 3: Evaluating stage_runtime model...")
    model.evaluate()

    logger.info("Stage_runtime pipeline completed.")


def run_op_card_pipeline():
    """Complete op_card model pipeline: dataset generation -> training -> evaluation"""
    logger.info("Starting op_card pipeline...")

    # 1. Generate dataset
    logger.info("Step 1: Generating op_card dataset...")
    generate_op_card_dataset()

    # 2. Train model
    logger.info("Step 2: Training op_card model...")
    model = train_op_card_model(label_col="output_rows", dataset_name="op_card_dataset", onnx_model_name="op_card")

    # 3. Evaluate model
    logger.info("Step 3: Evaluating op_card model...")
    model.evaluate()

    logger.info("Op_card pipeline completed.")


def run_word2vec_pipeline():
    """Complete word2vec model pipeline: dataset generation -> training"""
    logger.info("Starting word2vec pipeline...")

    # 1. Generate dataset
    logger.info("Step 1: Generating word2vec dataset...")
    dataset_file_path = generate_word2vec_dataset()

    # 2. Train tokenizer
    logger.info("Step 2: Training tokenizer...")
    tokenizer = train_tokenizer(dataset_name="word2vec_dataset", tokenizer_name="word2vec_tokenizer")

    # 3. Train word2vec model
    logger.info("Step 3: Training word2vec model...")
    word2vec_model = Word2VecModule()
    word2vec_model.tokenizer = tokenizer
    if model_dir_path is None:
        logger.error("Environment variable MODEL_DIR is not set.")
        return
    word2vec_model.train_word2vec(dataset_file_path=dataset_file_path).save_word2vec(model_dir_path / "word2vec.model")

    logger.info("Word2vec pipeline completed.")


@click.command()
@click.option(
    "--operation",
    "-o",
    type=click.Choice(["gen_dataset", "train", "eval", "pipeline"]),
    required=True,
    help="Type of operation to perform.",
)
@click.option(
    "--target",
    "-t",
    type=click.Choice(
        [
            "stage_runtime",
            "stage_runtime_train",
            "stage_runtime_eval",
            "op_card",
            "op_card_train",
            "op_card_eval",
            "word2vec",
            "tokenizer",
            "all",
        ]
    ),
    default="all",
    help="Specific target for the operation.",
)
@click.option(
    "--dataset",
    "-d",
    type=str,
    help="Dataset name for evaluation (only used with eval-model operation).",
)
@click.option(
    "--merge-datasets",
    "-m",
    is_flag=True,
    default=False,
    help="If specified, merge all CSV files in each directory into a single dataset for evaluation. Otherwise, process each CSV file separately.",
)
def main(operation, target, dataset, merge_datasets):
    log_dir = Path("run_pipeline_logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    start_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger.add(
        f"{log_dir}/{operation}_{target}_{start_time}.log",
        rotation="10 MB",
        retention="10 days",
        enqueue=True,
        level="DEBUG",
    )

    if operation == "gen_dataset":
        match target:
            case "stage_runtime_eval":
                generate_stage_runtime_dataset(for_train=False)
            case "stage_runtime_train":
                generate_stage_runtime_dataset(for_train=True)
            case "op_card_eval":
                generate_op_card_dataset(for_train=False)
            case "op_card_train":
                generate_op_card_dataset(for_train=True)
            case "word2vec":
                generate_word2vec_dataset()
            case _:
                logger.error(f"Unknown target for generate-dataset: {target}")

    elif operation == "train":
        if target in ["stage_runtime_train", "stage_runtime"]:
            train_stage_runtime_model(dataset_name="stage_runtime_training", onnx_model_name="stage_runtime")
        elif target in ["op_card_train", "op_card"]:
            train_op_card_model(label_col="output_rows", dataset_name="op_card_training", onnx_model_name="op_card")
        elif target == "word2vec":
            train_word2vec_model(dataset_name="word2vec_dataset", model_name="word2vec.model")
        else:
            logger.error(f"Unknown target for train-model: {target}")
            return

    elif operation == "eval":
        if dataset is None:
            logger.error("Dataset name is required for eval-model operation. Use --dataset option.")
            return

        if target in ["stage_runtime_eval", "stage_runtime"]:
            eval_stage_runtime_model(
                dataset_name=dataset, onnx_model_name="stage_runtime", merge_datasets=merge_datasets
            )
        elif target in ["op_card_eval", "op_card"]:
            eval_op_card_model(dataset_name=dataset, onnx_model_name="op_card", merge_datasets=merge_datasets)
        else:
            logger.error(f"Unknown target for eval-model: {target}")
            return

    elif operation == "pipeline":
        match target:
            case "stage_runtime":
                run_stage_runtime_pipeline()
            case "op_card":
                run_op_card_pipeline()
            case "word2vec":
                run_word2vec_pipeline()
            case "all":
                run_word2vec_pipeline()
                run_op_card_pipeline()
                run_stage_runtime_pipeline()
            case _:
                logger.error(f"Unknown target for pipeline: {target}")
    else:
        logger.error(f"Unknown operation: {operation}")


if __name__ == "__main__":
    main()
