import argparse
from huggingface_hub import snapshot_download
from benchmarks.robocasa.data_registry import DATASET_NAMED_MIXTURES


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('destination')
    args = parser.parse_args()
    snapshot_download('nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim', repo_type='dataset', local_dir=args.destination, allow_patterns=[f'{name}/*' for name, _, _ in DATASET_NAMED_MIXTURES['fourier_gr1_unified_1000']])
