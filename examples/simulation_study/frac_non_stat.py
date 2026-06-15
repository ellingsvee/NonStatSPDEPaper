from __future__ import annotations

from examples.simulation_study.runner import (
    run_study,
)
from examples.simulation_study.experiments import load_experiments


EXPERIMENTS = load_experiments()


def main() -> None:
    for exp in EXPERIMENTS:
        run_study(exp)


if __name__ == "__main__":
    main()
