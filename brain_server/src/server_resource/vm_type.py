from enum import Enum
from typing import Optional

from common.bs_config import BSConfig


class CloudStorage:
    def __init__(
        self,
        iops_base: float,
        cloud_storage_bandwidth: float,
        iops_peak: Optional[float] = None,
        cloud_storage_bandwidth_peak: Optional[float] = None,
    ):
        self.iops_base = iops_base  # IOPS base unit in ten-thousands
        self.iops_peak = iops_peak if iops_peak else iops_base  # Burst IOPS
        self.cloud_storage_bandwidth = cloud_storage_bandwidth  # Cloud storage bandwidth base, in Gbit/s
        self.cloud_storage_bandwidth_peak = (
            cloud_storage_bandwidth_peak if cloud_storage_bandwidth_peak else cloud_storage_bandwidth
        )  # Burst cloud storage bandwidth


class LocalStorage:
    class LocalStorageType(Enum):
        SSD = "SSD"
        HDD = "HDD"

    def __init__(self, local_storage_type: LocalStorageType, local_storage_gb: int = 0):
        self.local_storage_type = local_storage_type
        self.local_storage_gb = local_storage_gb


class NetworkConfig:
    def __init__(self, bandwidth: float, pps: int, peak_bandwidth: Optional[float] = None):
        self.bandwidth = bandwidth  # Network bandwidth, in Gbit/s
        self.pps = pps  # Network packet send/receive in ten-thousands
        self.peak_bandwidth = peak_bandwidth if peak_bandwidth else bandwidth  # Burst bandwidth


class VMType:
    def __init__(
        self,
        name,
        cpu,
        memory_gb,
        price_per_hour,
        network: NetworkConfig,
        cloud_storage: Optional[CloudStorage] = None,
        local_storage: Optional[LocalStorage] = None,
    ):
        self.name = name
        self.cpu = cpu
        self.memory_gb = memory_gb
        self.network = network
        self.cloud_storage: Optional[CloudStorage] = cloud_storage
        self.local_storage: Optional[LocalStorage] = local_storage
        self.price_per_hour = price_per_hour
        # TODO spot instance

    def __repr__(self):
        return (
            f"VMType(name={self.name}, cpu={self.cpu}, memory_gb={self.memory_gb}, "
            f"price_per_hour={self.price_per_hour:.4f}, "
            f"network={self.network}, cloud_storage={self.cloud_storage}, "
            f"local_storage={self.local_storage})"
        )

    def get_price_per_second(self) -> float:
        """
        TODO: Spot Instance price
        Get price per second
        """
        return self.price_per_hour / 3600


# Some Aliyun VM types, some with too high configuration for experiments are omitted
# price ref: https://www.alibabacloud.com/tc/product/ecs?_p_lc=1&spm=a2798.12277262.9556232360.77.4ead55990so7uh
_vm_types: dict[str, VMType] = {
    # General purpose
    "ecs.g8i.large": VMType(
        name="ecs.g8i.large",
        cpu=2,
        memory_gb=8,
        price_per_hour=0.1188,
        network=NetworkConfig(2.5, 100, 15),
        cloud_storage=CloudStorage(2.5, 2, 20.0, 10),
    ),
    "ecs.g8i.xlarge": VMType(
        name="ecs.g8i.xlarge",
        cpu=4,
        memory_gb=16,
        price_per_hour=0.2376,
        network=NetworkConfig(4, 120, 15),
        cloud_storage=CloudStorage(5, 2.5, 20.0, 10),
    ),
    "ecs.g8i.2xlarge": VMType(
        name="ecs.g8i.2xlarge",
        cpu=8,
        memory_gb=32,
        price_per_hour=0.4752,
        network=NetworkConfig(6, 160, 15),
        cloud_storage=CloudStorage(6, 4, 20.0, 10),
    ),
    # Compute optimized
    "ecs.c8i.large": VMType(
        name="ecs.c8i.large",
        cpu=2,
        memory_gb=4,
        price_per_hour=0.0972,
        network=NetworkConfig(2.5, 100, 15),
        cloud_storage=CloudStorage(2.5, 2, 20.0, 10),
    ),
    "ecs.c8i.xlarge": VMType(
        name="ecs.c8i.xlarge",
        cpu=4,
        memory_gb=8,
        price_per_hour=0.1944,
        network=NetworkConfig(4, 120, 15),
        cloud_storage=CloudStorage(5, 2.5, 20.0, 10),
    ),
    "ecs.c8i.2xlarge": VMType(
        name="ecs.c8i.2xlarge",
        cpu=8,
        memory_gb=16,
        price_per_hour=0.3888,
        network=NetworkConfig(6, 160, 15),
        cloud_storage=CloudStorage(6, 4, 20.0, 10),
    ),
    # Memory optimized
    "ecs.r8i.large": VMType(
        name="ecs.r8i.large",
        cpu=2,
        memory_gb=16,
        price_per_hour=0.1503,
        network=NetworkConfig(2.5, 100, 15),
        cloud_storage=CloudStorage(2.5, 2, 20, 10),
    ),
    "ecs.r8i.xlarge": VMType(
        name="ecs.r8i.xlarge",
        cpu=4,
        memory_gb=32,
        price_per_hour=0.3006,
        network=NetworkConfig(4, 120, 15),
        cloud_storage=CloudStorage(5, 2.5, 20, 10),
    ),
    "ecs.r8i.2xlarge": VMType(
        name="ecs.r8i.2xlarge",
        cpu=8,
        memory_gb=64,
        price_per_hour=0.6012,
        network=NetworkConfig(6, 160, 15),
        cloud_storage=CloudStorage(6, 4, 20, 10),
    ),
}


def get_vm_types(config: Optional[BSConfig]) -> list[VMType]:
    # Get all VMTypes and convert to list
    if config and config.allow_vm_types:
        filtered_vm_types = {name: _vm_types[name] for name in config.allow_vm_types if name in _vm_types}
        sorted_vm_types = sorted(filtered_vm_types.values(), key=lambda vm_type: vm_type.name)
    else:
        sorted_vm_types = sorted(_vm_types.values(), key=lambda vm_type: vm_type.name)
    return list(sorted_vm_types)


# name => idx (regardless of config's allow_vm_types)
vm_types_idx = {vm_type.name: index for index, vm_type in enumerate(get_vm_types(config=None))}


def get_vm_types_idx() -> dict[str, int]:
    return vm_types_idx


def get_idx_by_vm_type_name(name: str) -> int:
    """
    Get index by VMType name.
    :param name: VMType name
    :return: VMType index
    """
    if name not in vm_types_idx:
        raise ValueError(f"get_idx_by_vm_type VMType {name} not found.")
    return vm_types_idx[name]


def get_vm_type_by_name(name: str) -> VMType:
    """
    Get VMType by name.
    :param name: VMType name
    :return: VMType object
    """
    if name not in _vm_types:
        raise ValueError(f"get_vm_type_by_name VMType {name} not found.")
    return _vm_types[name]
