import sys

from kubeflow.trainer import CustomTrainer, TrainerClient
from kubeflow.trainer.backends.container.types import ContainerBackendConfig
from kubeflow.trainer.types import types


def train():
    import importlib
    import os
    import sys

    print("train python:", sys.executable, "torchrun:", "TORCHELASTIC_RUN_ID" in os.environ)
    for name in ("six", "torch", "humanize"):
        try:
            importlib.import_module(name)
            print("  import", name, "ok")
        except ImportError as e:
            print("  import", name, "FAILED:", e)


image, kind = sys.argv[1:]
client = TrainerClient(
    backend_config=ContainerBackendConfig(container_runtime="docker", pull_policy="IfNotPresent")
)
for packages in [None] if kind == "syssite" else [None, ["humanize"]]:
    print(f"\n----- train packages_to_install={packages}", flush=True)
    name = client.train(
        trainer=CustomTrainer(
            func=train, image=image, num_nodes=1, packages_to_install=packages
        )
    )
    try:
        client.wait_for_job_status(name, timeout=300)
    except Exception as e:
        print(type(e).__name__, str(e).splitlines()[0])
    print("status:", client.get_job(name).status)
    print("\n".join(client.get_job_logs(name)))
    client.delete_job(name)

print("\n----- get_runtime_packages", flush=True)
client.get_runtime_packages(
    types.Runtime(
        name="custom",
        trainer=types.RuntimeTrainer(
            trainer_type=types.TrainerType.CUSTOM_TRAINER, framework="torch", image=image
        ),
        kind=types.RuntimeKind.TRAINING_RUNTIME,
    )
)
