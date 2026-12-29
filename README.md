# Function-structured generative design (FSGD)

Core implementation for *Function-structured generative design of coupled physical systems*.

FSGD learns to propose several designs for a requested response vector. It fits a local linear map around each training record and uses its singular vectors to separate directions that preserve responses to first order from directions that change them. A conditional variational autoencoder generates bounded designs. A frozen surrogate predicts responses and feasibility for ranking.

## Install and test

From the repository root, in a Python environment with PyTorch support, run

~~~sh
python -m pip install -r requirements.txt
python test_fsgd.py -v
~~~

The tests use random arrays in memory. They check local bases, tied responses, invalid inputs and a one-epoch training and selection run on CPU. They require no external data.

## Run on your own training records

Supply four aligned numeric arrays. Use only training records because the method fits response statistics, local bases and both networks on all supplied rows.

| Argument | Shape | Contents |
| --- | --- | --- |
| conditions | (N, C) | Operating conditions scaled to [0, 1] |
| designs | (N, D) | Design and specification coordinates scaled to [0, 1] |
| responses | (N, 6) | Nonnegative raw responses with total cost in column six |
| feasible | (N,) | Binary feasibility labels, with 1 indicating feasible |

Scale each input coordinate using its prescribed lower and upper bounds. Keep those bounds for converting selected designs back to physical units. Use at least four records, including one feasible record. The full neighborhood requires at least 33 records.

~~~python
from fsgd import run

result = run(conditions, designs, responses, feasible, seed=0, device="cpu")
for row, design, score in zip(result["target_indices"], result["designs"], result["scores"]):
    print(row, design, score)
~~~

For GPU execution, pass a supported PyTorch device such as "cuda". All training tensors and local bases must fit on that device. To hold a coordinate fixed during candidate scoring, pass a dictionary such as `fixed={0: 0.5}`. Keys are zero-based design columns and values are normalized. Training records remain unchanged.

Each output row corresponds to one target. The dictionary also contains `distances` and `probabilities` for the selected candidates. These are surrogate predictions. Validate feasibility independently before using a design. The library writes no files.

## Method and defaults

- [geometry.py](geometry.py) applies log1p and median/MAD scaling, fits least-squares maps on up to 32 nearest response neighbors and retains up to eight null-space and three leading directions. Missing directions are zero-padded. A standard deviation floor handles constant responses.
- [models.py](models.py) defines the surrogate, two-branch generator and geometric and KL penalties. Each hidden stack has three 256-unit layers with LayerNorm and SiLU.
- [fsgd.py](fsgd.py) trains with AdamW, batches of 1,024 and weight decay of 0.00001. The surrogate and generator use learning rates of 0.001 and 0.0005, epoch limits of 40 and 80 and patience of 8 and 12. Monitoring uses up to 4,096 fixed training rows per model and provides no independent estimate of generalization.
- Selection starts with the lowest-cost feasible record and adds farthest points from the 1,536 lowest-cost feasible records until it reaches 12 targets or exhausts the pool. Each target receives 64 candidates with latent standard deviations of 1.0 and 0.1. The lowest score wins. The score adds Euclidean target distance, twice the predicted probability of infeasibility and 0.1 times the mean predicted standardized response.

The source code is distributed under the [MIT License](LICENSE).
