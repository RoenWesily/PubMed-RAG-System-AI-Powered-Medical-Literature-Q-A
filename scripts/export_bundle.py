"""Build a standalone downloadable deployment archive."""

from ehai.model_export import build_deployment_bundle


if __name__ == "__main__":
    print(build_deployment_bundle())
