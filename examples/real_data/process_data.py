from __future__ import annotations

import argparse

from examples.real_data.data_utils import load_processed, plot_split, save_processed
from examples.real_data.specs import load_spec, with_quick_overrides


def main() -> None:
    parser = argparse.ArgumentParser(description="Process a real-data SPDE dataset.")
    parser.add_argument("--spec", default="precip", help="Spec name or JSON path.")
    parser.add_argument("--quick", action="store_true", help="Use a small debug split.")
    args = parser.parse_args()

    spec = load_spec(args.spec)
    if args.quick:
        spec = with_quick_overrides(spec)

    out = save_processed(spec)
    processed = load_processed(out)
    plot_split(processed, spec.analysis_dir / "processed_data.png")
    print(f"Wrote processed data to {out}")
    print(f"Wrote processed-data plot to {spec.analysis_dir / 'processed_data.png'}")


if __name__ == "__main__":
    main()
