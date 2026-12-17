"""Train an adapter or compare it with the unchanged base model."""

import argparse
import json

from northstar.data import load_data
from northstar.evaluation import benchmark
from northstar.generation import Generator
from northstar.retrieval import Retriever
from northstar.settings import load_settings
from northstar.training import train


def main():
    """Run the requested operation using the shared project configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate", "train-and-evaluate"))
    args = parser.parse_args()
    settings = load_settings()
    documents, examples, cases = load_data(settings)

    if args.action != "evaluate":
        train(settings, examples)
        print(f"Adapter saved to {settings.adapter_dir}")
    if args.action == "train":
        return

    index = Retriever(documents, settings)
    try:
        result = benchmark(
            settings,
            cases,
            index,
            Generator(settings),
            report_dir=settings.artifact_dir / "reports",
        )
        print(json.dumps(result["aggregate"], indent=2))
        print(f"Reports saved to {settings.artifact_dir / 'reports'}")
    finally:
        index.close()


if __name__ == "__main__":
    main()
