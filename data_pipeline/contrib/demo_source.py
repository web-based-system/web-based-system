"""Executable example for a teammate's adapter. This source is always mock."""
from data_pipeline.providers import SyntheticProvider

def make_provider(*, dataset_id, dataset_version, **options):
    if options:
        raise ValueError("Demo source takes no options")
    return SyntheticProvider(dataset_id, dataset_version)
