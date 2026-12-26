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

`train` and `val` can be Hugging Face datasets (also streaming), PyTorch datasets, ray
datasets or a `DataLoader`. Images of Hugging Face datasets become tensors of integers from 0
to 255, which needs `pillow`. `transform` is a function applied to each batch. All other
options go to the loader, such as `batch_size` and `num_workers`.

A sample that fails to load is skipped with a warning, so the batch gets smaller. If a whole
batch fails, the one next to it is used twice. Training stops when more than 100 samples fail,
counted separately for training and validation. Change the limit with `skip_errors`, or set it
to 0 to stop at the first error. This does not work for streaming and ray datasets or a finished
`DataLoader`, where any error stops the run. Errors in `collate_fn` and `transform` always do.
