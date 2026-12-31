# Function-structured generative design (FSGD)

Core implementation for *Function-structured generative design of coupled physical systems*.

FSGD learns local design directions from the 32 nearest neighbors in standardized response space. A shared neural encoder processes paired design and response differences. The network combines the mean neighbor embedding with the reference record and uses Gram¨CSchmidt orthogonalization to produce eight function-preserving and three function-optimizing directions.

The geometry network learns from reference projectors computed by local least squares and singular value decomposition during training. A conditional variational autoencoder uses the learned directions to generate bounded designs. A proposal network predicts 16 latent pairs per target in one pass. A frozen surrogate ranks the candidates by response distance, feasibility and mean standardized response.

## Install and test

From the repository root, in a Python environment with PyTorch support, run

~~~sh
python -m pip install -r requirements.txt
python test_fsgd.py -v
~~~

The tests use random arrays in memory. They check local bases, tied responses, invalid inputs and a one-epoch training and selection run on CPU. They require no external data.

## Run on your own training records

Supply four aligned numeric arrays. Use training records only.

| Argument | Shape | Contents |
| --- | --- | --- |
| conditions | (N, C) | Operating conditions scaled to [0, 1] |
| designs | (N, D) | Design and specification coordinates scaled to [0, 1] |
| responses | (N, 6) | Nonnegative raw responses with total cost in column six |
| feasible | (N,) | Binary feasibility labels, with 1 indicating feasible |

Scale each input coordinate using its prescribed lower and upper bounds. Keep those bounds for converting selected designs back to physical units. Supply at least 33 records, including one feasible record, and at least 11 design coordinates.

~~~python
from fsgd import run

result = run(conditions, designs, responses, feasible, seed=0, device="cpu")
for row, design, score in zip(result["target_indices"], result["designs"], result["scores"]):
    print(row, design, score)
~~~

For GPU execution, pass a supported PyTorch device such as "cuda". All training tensors and local bases must fit on that device. To hold a coordinate fixed during proposal training and candidate scoring, pass a dictionary such as `fixed={0: 0.5}`. Keys are zero-based design columns and values are normalized. Training records remain unchanged.

Each output row corresponds to one target. The dictionary also contains `distances` and `probabilities` for the selected candidates. These are surrogate predictions. Validate feasibility independently before using a design. The library writes no files.

## Training

The geometry network uses two hidden layers of 128 units per encoder and fusion network. Training uses 90% of the reference records and selects the lowest validation projector loss on the remaining 10%. The surrogate and generator then train in sequence with the learned directions fixed. Finally, the proposal network trains through the frozen decoder and surrogate using a soft minimum of response distances, a feasibility penalty and a latent diversity term.

| Stage | Batch size | Learning rate | Maximum epochs |
| --- | --- | --- | --- |
| Functional geometry | 512 | 0.0008 | 30 |
| Surrogate | 2048 | 0.001 | 100 |
| Generator | 2048 | 0.0005 | 100 |
| Latent proposals | 256 | 0.00001 | 15 |

The source code is distributed under the [MIT License](LICENSE).
