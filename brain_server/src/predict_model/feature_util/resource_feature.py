import numpy as np
from server_resource.vm_type import get_vm_type_by_name
from scheduler.common.stage_resource import StageResource

RESOURCE_FEATURE_KEYS = [
    "count",
    "cpus",
    "memory_gb",
    "network_bandwidth",
    "network_pps",
    "network_peak_bandwidth",
    "cloud_storage_iops_base",
    "cloud_storage_iops_peak",
    "cloud_storage_bandwidth",
    "cloud_storage_bandwidth_peak",
    "local_storage_is_ssd",
    "local_storage_gb",
]


class ResourceFeature:
    FEATURE_LEN = len(RESOURCE_FEATURE_KEYS)

    def __init__(self, stage_resource: StageResource):
        self.count = stage_resource.vm_count
        self.vm_type = get_vm_type_by_name(stage_resource.vm_spec_name)
        self.feature_vector = np.zeros(ResourceFeature.FEATURE_LEN, dtype=int)

    @classmethod
    def get_feature_colnames(cls) -> list[str]:
        """
        Returns the feature column names for the resource features.
        """
        return RESOURCE_FEATURE_KEYS

    def encode(self) -> np.ndarray:
        values = [
            self.count,
            self.vm_type.cpu,
            self.vm_type.memory_gb,
            self.vm_type.network.bandwidth,
            self.vm_type.network.pps,
            self.vm_type.network.peak_bandwidth,
            self.vm_type.cloud_storage.iops_base if self.vm_type.cloud_storage else 0,
            self.vm_type.cloud_storage.iops_peak if self.vm_type.cloud_storage else 0,
            self.vm_type.cloud_storage.cloud_storage_bandwidth if self.vm_type.cloud_storage else 0,
            self.vm_type.cloud_storage.cloud_storage_bandwidth_peak if self.vm_type.cloud_storage else 0,
            1.0 if self.vm_type.local_storage and self.vm_type.local_storage.local_storage_type == "SSD" else 0,
            self.vm_type.local_storage.local_storage_gb if self.vm_type.local_storage else 0,
        ]
        self.feature_vector[:] = values
        return self.feature_vector

    @property
    def vector(self) -> np.ndarray:
        return self.feature_vector

    @property
    def length(self) -> int:
        assert len(self.feature_vector) == ResourceFeature.FEATURE_LEN, (
            "Feature vector length does not match expected length."
        )
        return ResourceFeature.FEATURE_LEN

    def __repr__(self):
        return f"ResourceFeature(resource_feature_vector={self.feature_vector})"
