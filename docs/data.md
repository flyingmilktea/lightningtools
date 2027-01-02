# Data

Each sample has to be a dictionary, and its keys are the names used in the rest of the config:

```python
def __getitem__(self, index):
    return {"image": self.images[index], "label": self.labels[index]}
```

For datasets that return tuples, such as those of torchvision, name the values in the config:

```yaml
data:
  train: {_target_: my_project.Digits}
  names: [image, label]
```

`train` and `val` can be Hugging Face datasets (also streaming), PyTorch datasets, lists of
dictionaries, ray datasets or a `DataLoader`. Images of Hugging Face datasets become tensors of integers from 0
to 255, which needs `pillow`. `transform` is a function applied to each batch. All other
options go to the loader, such as `batch_size` and `num_workers`.

## Preparing samples

`nodes` is a list of functions to run on each sample, such as loading a file and trimming it.
They run in the order written, in the workers:

```yaml
data:
  train: {_target_: my_project.list_files, split: train}   # returns [{"path": ..., "text": ...}, ...]
  nodes:
    - {fn: my_project.load_audio}                     # def load_audio(path): return {"audio": ...}
    - {fn: my_project.add_noise, train_only: true}    # def add_noise(audio): return {"audio": ...}
    - {fn: my_project.spectrum}                       # returns {"mel": ..., "energy": ...}
  keep: [mel, text]
  collate_fn: my_project.pad                          # for samples of different lengths
```

The options are the same as for nodes of a [pipeline](config.md#pipelines): `fn`, `inputs`,
`output` and `train_only`. Each function can use the values of the sample and of all nodes before
it. `keep` has the names that go into the batch, which is everything without it.

This needs a dataset with an index, so not streaming or ray datasets or a finished `DataLoader`.
See [data_nodes.yaml](../examples/recipes/configs/data_nodes.yaml) for a complete example.

### Mixing datasets

To mix datasets that have to be loaded in different ways, give each one its own nodes with
`lightningtools.data.prepare`. It returns a normal dataset, so it works with everything that
combines them:

```yaml
data:
  train:
    _target_: torch.utils.data.ConcatDataset
    datasets:
      - _target_: lightningtools.data.prepare
        dataset: {_target_: my_project.list_podcasts}   # returns [{"path": ...}, ...]
        nodes: [{fn: my_project.load_mp3}, {fn: my_project.spectrum}]
        keep: [mel]
      - _target_: lightningtools.data.prepare
        dataset: {_target_: my_project.list_features}
        nodes: [{fn: my_project.load_mel}]
        keep: [mel]
  nodes:                                                # optional, runs on all of them afterwards
    - {fn: my_project.add_noise, train_only: true}
```

They all need the same names in `keep` to be in one batch. `train_only` does not work in `prepare`,
since `train` and `val` each have their own.

## Samples that fail to load

A sample that fails to load is skipped with a warning, so the batch gets smaller. If a whole
batch fails, the one next to it is used twice. Training stops when more than 100 samples fail,
counted separately for training and validation. Change the limit with `skip_errors`, or set it
to 0 to stop at the first error. This does not work for streaming and ray datasets or a finished
`DataLoader`, where any error stops the run. Errors in `collate_fn` and `transform` always do, and so
do mistakes in the config such as a missing input.

## Skipping samples on purpose

Raise `SkipSample` to leave out a sample that you do not want, such as a clip that is too short:

```python
from lightningtools.data import SkipSample


def trim_silence(audio):
    audio = remove_silence(audio)
    if len(audio) < 32000:
        raise SkipSample("too short")
    return {"audio": audio}
```

It works in every function that loads a sample, in `nodes` as well as in your own dataset. These
samples do not count towards `skip_errors`. The log has one line with how many there were for each
reason, such as `skipped 312 of 13100 samples: too short (290), too long (22)`. So leave anything
that differs between samples out of the reason. It is an error if every sample is skipped.

This does not work for streaming and ray datasets or a finished `DataLoader` either.
