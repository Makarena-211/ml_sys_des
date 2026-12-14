"""Run the lightweight capstone invariants without an external test runner."""
from test_capstone import (
    test_generator_reproducibility,
    test_no_label_or_future_fields_in_features,
    test_point_in_time_excludes_late_ingestion_and_future,
    test_batch_allocator_enforces_capacity_and_surfaces_fallback,
)

checks = (
    test_point_in_time_excludes_late_ingestion_and_future,
    test_generator_reproducibility,
    test_no_label_or_future_fields_in_features,
    test_batch_allocator_enforces_capacity_and_surfaces_fallback,
)
for check in checks:
    check()
    print(f"PASS {check.__name__}")
print(f"{len(checks)} checks passed")
