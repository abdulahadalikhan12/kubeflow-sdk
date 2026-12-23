import sys

from kubeflow.trainer import CustomTrainer, TrainerClient
from kubeflow.trainer.backends.container.types import ContainerBackendConfig
from kubeflow.trainer.types import types


def train():
    import os
    import sys

    print("python:", sys.executable)
    print("started by torchrun:", "TORCHELASTIC_RUN_ID" in os.environ)
    print("rank/world:", os.environ.get("RANK"), "/", os.environ.get("WORLD_SIZE"))
    import torch

    print("torch:", torch.__version__)
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        import torch.distributed as dist

        dist.init_process_group("gloo")
        value = torch.ones(1)
        dist.all_reduce(value)
        print("all_reduce:", value.item())
        dist.destroy_process_group()


image, nodes = sys.argv[1], [int(n) for n in sys.argv[2].split(",")]
client = TrainerClient(
    backend_config=ContainerBackendConfig(container_runtime="docker", pull_policy="IfNotPresent")
)
for num_nodes in nodes:
    print(f"\n----- {image} num_nodes={num_nodes}", flush=True)
    name = client.train(trainer=CustomTrainer(func=train, image=image, num_nodes=num_nodes))
    try:
        client.wait_for_job_status(name, timeout=300)
    except Exception as e:
        print(type(e).__name__, str(e).splitlines()[0])
    job = client.get_job(name)
    print("status:", job.status, [(s.name, s.status) for s in job.steps])
    print("\n".join(client.get_job_logs(name)))
    client.delete_job(name)

print(f"\n----- {image} get_runtime_packages", flush=True)
client.get_runtime_packages(
    types.Runtime(
        name="custom",
        trainer=types.RuntimeTrainer(
            trainer_type=types.TrainerType.CUSTOM_TRAINER, framework="torch", image=image
        ),
        kind=types.RuntimeKind.TRAINING_RUNTIME,
    )
)
