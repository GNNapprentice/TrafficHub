"""Optional private Modal function. Deployment alone does not submit a fit."""

import modal

app = modal.App("traffichub-training")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "numpy==2.4.6",
        "torch==2.11.0",
        "scipy==1.17.1",
        "pydantic==2.14.3",
        "networkx==3.6.1",
    )
    .add_local_python_source("odlab")
)


@app.function(
    image=image,
    gpu="T4",
    timeout=900,
    max_containers=1,
    min_containers=0,
    scaledown_window=15,
)
def fit(x, y, test, adjacency, seed, diffuse):
    import io
    from queue import Queue
    from concurrent.futures import ThreadPoolExecutor
    import torch
    from odlab.study import neural_fit

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    updates = Queue()
    weights = io.BytesIO()

    def report(epoch, epochs, loss):
        updates.put((epoch, epochs, loss))

    with ThreadPoolExecutor(max_workers=1) as executor:
        job = executor.submit(
            neural_fit,
            x,
            y,
            test,
            torch.as_tensor(adjacency),
            seed,
            diffuse,
            report,
            weights,
            "cuda",
        )
        job.add_done_callback(lambda _: updates.put(None))
        batch = []
        while (entry := updates.get()) is not None:
            batch.append(entry)
            if len(batch) == 10:
                yield "epochs", batch
                batch = []
        if batch:
            yield "epochs", batch
        estimates, draws = job.result()
        yield "result", (estimates, draws, weights.getvalue())
