"""Only a worker administrator can select a remote backend."""

import os


def backend(neural):
    if not neural:
        return "cpu"
    name = os.environ.get("TRAFFICHUB_COMPUTE", "cpu")
    if name == "cpu":
        return name
    if name != "modal" or os.environ.get("TRAFFICHUB_ALLOW_GPU") != "yes":
        raise ValueError("GPU jobs disabled by worker policy.")
    return name


def remote_fit(x, y, test, a, seed, diffuse, log, checkpoint=None):
    if backend(True) != "modal":
        raise ValueError("Remote training disabled.")
    import modal

    fn = modal.Function.from_name("traffichub-training", "fit")
    for kind, payload in fn.remote_gen(x, y, test, a.numpy(), seed, diffuse):
        if kind == "epochs":
            for entry in payload:
                log(*entry)
        elif kind == "result":
            estimates, draws, weights = payload
            if checkpoint is not None:
                checkpoint.write_bytes(weights)
            return estimates, draws
    raise RuntimeError("Training ended without a checkpoint.")
