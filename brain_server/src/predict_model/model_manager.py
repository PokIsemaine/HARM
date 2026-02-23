from pathlib import Path
from typing import Optional
from loguru import logger
import threading

from common.bs_config import BSConfig
from predict_model.models.card_model import OpCardModel
from predict_model.models.stage_runtime_model import StageRuntimeModel


class ModelManager:
    """
    Global singleton model manager, loaded once when BrainServer starts
    ONNX Runtime models are thread-safe and can be shared in multi-threading
    For multi-process scenarios, each child process will inherit the parent process's model instance
    """

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        self._initialized = True
        self._op_card_model: Optional[OpCardModel] = None
        self._stage_runtime_model: Optional[StageRuntimeModel] = None
        self._model_dir: Optional[Path] = None
        self._is_loaded = False
        logger.info("ModelManager instance created")

    def initialize(self, model_dir: Path, force_reload: bool = False):
        """
        Initialize and load models (usually called once when BrainServer starts)

        Args:
            model_dir: Model directory path
            force_reload: Whether to force reload models
        """
        with self._lock:
            if self._is_loaded and not force_reload:
                logger.info(f"Models already loaded, skipping duplicate loading (model_dir={model_dir})")
                return

            if not model_dir or not Path(model_dir).exists():
                logger.warning(f"Model directory does not exist: {model_dir}, skipping model loading")
                return

            self._model_dir = Path(model_dir)

            # Load OP_CARD model
            op_card_model_path = self._model_dir / "op_card.onnx"
            if not op_card_model_path.exists():
                logger.error(f"OP_CARD model file does not exist: {op_card_model_path}")
                raise FileNotFoundError(f"OP_CARD model file does not exist: {op_card_model_path}")

            logger.info(f"Loading OP_CARD model: {op_card_model_path}")
            self._op_card_model = OpCardModel()
            self._op_card_model.load_onnx_model(op_card_model_path)
            logger.info("OP_CARD model loaded successfully")

            # Load Stage Runtime model
            stage_runtime_model_path = self._model_dir / "stage_runtime.onnx"
            if not stage_runtime_model_path.exists():
                logger.error(f"Stage Runtime model file does not exist: {stage_runtime_model_path}")
                raise FileNotFoundError(f"Stage Runtime model file does not exist: {stage_runtime_model_path}")

            logger.info(f"Loading Stage Runtime model: {stage_runtime_model_path}")
            self._stage_runtime_model = StageRuntimeModel()
            self._stage_runtime_model.load_onnx_model(stage_runtime_model_path)
            logger.info("Stage Runtime model loaded successfully")

            self._is_loaded = True
            logger.info(f"All prediction models loaded (model directory: {self._model_dir})")

    def get_op_card_model(self) -> OpCardModel:
        """Get OP_CARD model instance"""
        if not self._is_loaded or self._op_card_model is None:
            raise RuntimeError("OP_CARD model not initialized, please call ModelManager.initialize() first")
        return self._op_card_model

    def get_stage_runtime_model(self) -> StageRuntimeModel:
        """Get Stage Runtime model instance"""
        if not self._is_loaded or self._stage_runtime_model is None:
            raise RuntimeError("Stage Runtime model not initialized, please call ModelManager.initialize() first")
        return self._stage_runtime_model

    def is_loaded(self) -> bool:
        """Check if models are loaded"""
        return self._is_loaded

    def get_model_dir(self) -> Optional[Path]:
        """Get model directory path"""
        return self._model_dir

    @classmethod
    def reset(cls):
        """Reset singleton (mainly for testing)"""
        with cls._lock:
            if cls._instance:
                cls._instance._is_loaded = False
                cls._instance._op_card_model = None
                cls._instance._stage_runtime_model = None
                cls._instance._model_dir = None
            cls._instance = None
        logger.info("ModelManager reset")


# Create global instance
_global_model_manager = ModelManager()


def initialize_model_manager(config: BSConfig):
    """Initialize global model manager"""
    model_dir = config.model_dir
    if model_dir:
        _global_model_manager.initialize(Path(model_dir))
    else:
        logger.warning("Model directory not specified, skipping model manager initialization")


def get_model_manager() -> ModelManager:
    """Get global model manager instance"""
    return _global_model_manager
