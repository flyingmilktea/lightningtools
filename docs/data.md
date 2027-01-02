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

All other options go to the loader, such as `batch_size` and `num_workers`. Put those that differ
between training and validation in `train_dataloader` and `val_dataloader`.

## Kinds of datasets

`train` and `val` can be any of these:

| | `nodes`, `keep`, skipping samples | `transform` | Shuffled in training |
| --- | --- | --- | --- |
| PyTorch or Hugging Face dataset, list of dictionaries | Yes | Yes | Yes |
| Streaming Hugging Face dataset | No | Yes | Within `shuffle_buffer` samples |
| Other `IterableDataset` | No | Yes | No |
| Ray dataset | No | Yes | If you set `local_shuffle_buffer_size` |
| Finished `DataLoader` | No | No | As set in it |

`transform` is a function that gets each batch, and `nodes` get each sample. Images of Hugging Face
datasets become tensors of integers from 0 to 255, which needs `pillow`.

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

See [data_nodes.yaml](../examples/recipes/configs/data_nodes.yaml) for a complete example.

### Mixing datasets

To mix datasets that are loaded in different ways, give each one its own nodes with
`lightningtools.data.prepare`, which returns a normal dataset:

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

## Skipping samples

Where this does not work, any error stops the run, see [Kinds of datasets](#kinds-of-datasets).

### Samples that fail to load

They are skipped with a warning, so the batch gets smaller. If a whole batch fails, the one next to
it is used twice. Training stops when more than 100 samples fail, counted separately for training
and validation. Change the limit with `skip_errors`, or set it to 0 to stop at the first error.

Errors in `collate_fn` and `transform` always stop the run, and so do mistakes in the config such as
a missing input.

### Samples you do not want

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
samples do not count towards `skip_errors`. The log counts them by reason, such as
`skipped 312 of 13100 samples: too short (290), too long (22)`, so use the same few reasons.
