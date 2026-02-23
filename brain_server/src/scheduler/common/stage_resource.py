class StageResource:
    def __init__(self, vm_spec_idx: int, vm_count: int, vm_spec_name: str):
        # vm_spec_id: Index in the get_vm_types() list
        self.vm_spec_idx = vm_spec_idx
        self.vm_spec_name = vm_spec_name
        self.vm_count = vm_count

    @property
    def vm_price_per_second(self) -> float:
        from server_resource.vm_type import get_vm_type_by_name

        vm_type = get_vm_type_by_name(self.vm_spec_name)
        return vm_type.get_price_per_second() if vm_type else 0.0

    def __repr__(self):
        return (
            f"StageResource(vm_spec_idx={self.vm_spec_idx}, vm_spec_name={self.vm_spec_name}, vm_count={self.vm_count})"
        )
