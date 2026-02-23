from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Self
from loguru import logger
import json


@dataclass
class BSConfig:
    enable_mock_recommend: bool = True
    enable_mock_predict: bool = True
    enable_buy_instance: bool = True
    enable_resource_monitor: bool = True
    moo_solver: str = "nsga3"
    logs_dir: Path = Path("../logs")
    run_data_dir: Path = Path("../run_data")
    model_dir: Path = Path("./predict_model/models")
    executor_mode: str = "release"  # "debug" or "release"
    cold_start_time: int = 40000  # ms, cold start latency for a new ECS instance
    enable_new_resource_plan: bool = (
        True  # Whether to enable new resource plan during job execution, only ban resource update
    )
    stage_level_recommendation: bool = False  # Whether to do stage level recommendation(UDAO Baseline)
    enable_shared_pool_check_cond: bool = (
        True  # Whether to enable shared pool condition(cold start sensitive stage) for resource allocation
    )
    enable_shared_pool_prepare: bool = False
    shared_pool_prepare_config_file: Path = Path("../bs_config/shared_pool_prepare.json")
    prepare_config_id: Optional[str] = None  # ID for the prepare configuration

    allow_vm_types: Optional[list[str]] = None  # List of VM type names to consider
    # MOOScheduler process loop
    stage_runtime_check: bool = False  # Whether to perform runtime checks on recommendations
    enable_scope_policy: bool = False  # Whether to enable SCOPE shared pool shaper
    # MOO Algorithm parameters
    best_policy: str = "wun"  # wun/elbow
    wun_weight: Optional[list[float]] = None
    importance_choice: bool = False  # Whether to use importance choice for resource allocation

    enable_idle_realloc: bool = False  # Whether to enable idle resource reallocation
    wait_scheduled_time_threshold: float = 5  # seconds

    enable_async_recommend: bool = False  # Whether to enable asynchronous resource recommendation

    max_vm_count: int = 8  # Maximum number of VMs allowed, default is 8

    enable_cold_start_aware: bool = False  # Whether to enable cold start aware optimization

    def set_prepare_config_id(self, prepare_config_id: Optional[str]) -> Self:
        self.prepare_config_id = prepare_config_id
        return self

    def set_wun_weight(self, wun_weight: Optional[list[float]]) -> Self:
        self.wun_weight = wun_weight
        return self

    def enable_importance_choice(self, enable: bool) -> Self:
        self.importance_choice = enable
        return self

    def load_prepare_config(self) -> dict[str, int]:
        try:
            if self.prepare_config_id is None:
                raise ValueError("prepare_config_id is not set")
            with open(self.shared_pool_prepare_config_file, "r") as f:
                prepare_configs = json.load(f)
            if self.prepare_config_id not in prepare_configs:
                raise ValueError(f"prepare_config_id {self.prepare_config_id} not found in config file")
            logger.info(
                f"Loaded prepare config for ID {self.prepare_config_id}: {prepare_configs[self.prepare_config_id]}"
            )
            return prepare_configs[self.prepare_config_id]
        except FileNotFoundError:
            logger.error(f"Shared pool prepare config file {self.shared_pool_prepare_config_file} not found")
            return {}
        except Exception as e:
            logger.error(f"Error loading shared pool prepare config: {e}")
            return {}


def load_config(path: Path) -> BSConfig:
    try:
        with open(path, "r") as f:
            cfg_dict = json.load(f)
        if not isinstance(cfg_dict, dict):
            raise ValueError("Configuration file content is not a valid dictionary")
        # Convert logs_dir and run_data_dir to Path if present
        if "logs_dir" in cfg_dict:
            cfg_dict["logs_dir"] = Path(cfg_dict["logs_dir"])
        if "run_data_dir" in cfg_dict:
            cfg_dict["run_data_dir"] = Path(cfg_dict["run_data_dir"])
        if "model_dir" in cfg_dict:
            cfg_dict["model_dir"] = Path(cfg_dict["model_dir"])
        return BSConfig(**cfg_dict)
    except FileNotFoundError:
        logger.error(f"Configuration file {path} not found, using default configuration")
        return BSConfig()
    except Exception as e:
        logger.error(f"Error loading configuration file {path}: {e}")
        return BSConfig()
