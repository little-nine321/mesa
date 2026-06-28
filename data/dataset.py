import os.path as osp
import warnings

import numpy as np
import scipy.io as sio
import torch
from torch_geometric.data import Data, InMemoryDataset

warnings.filterwarnings('ignore', category=DeprecationWarning)


class CitationImbalancedDataset(InMemoryDataset):
    """
    Citation network dataset with imbalanced label distribution.

    Each .mat file contains:
      - ``attrb``: node attribute matrix (N x D)
      - ``network``: adjacency matrix (N x N, sparse)
      - ``group``: one-hot label matrix (N x C)

    The processed graph uses 80/10/10 random train/val/test splits.

    Parameters
    ----------
    root : str
        Root directory where ``raw/<name>.mat`` is located.
    name : str
        Dataset name (e.g., ``ACMv9_rs``, ``DBLPv7_ut``).
    """

    def __init__(self, root, name, transform=None, pre_transform=None, pre_filter=None):
        self.name = name
        self.root = root
        super().__init__(root, transform, pre_transform, pre_filter)
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

    @property
    def raw_file_names(self):
        return [f"{self.name}.mat"]

    @property
    def processed_file_names(self):
        return ['data.pt']

    def download(self):
        pass

    def process(self):
        path = osp.join(self.raw_dir, f'{self.name}.mat')
        net = sio.loadmat(path)
        X, A, Y = net['attrb'], net['network'], net['group']
        Y = np.argmax(Y, axis=1)

        edge_index = torch.tensor(np.array(A.nonzero()), dtype=torch.long)
        x = torch.from_numpy(X.astype(int)).to(torch.float)
        y = torch.from_numpy(Y).to(torch.int64)

        data = Data(edge_index=edge_index, x=x, y=y)

        idx = np.random.permutation(y.shape[0])
        n_train = int(len(idx) * 0.8)
        n_val = int(len(idx) * 0.1)

        train_mask = torch.zeros(y.shape[0], dtype=torch.bool)
        train_mask[idx[:n_train]] = True
        val_mask = torch.zeros(y.shape[0], dtype=torch.bool)
        val_mask[idx[n_train:n_train + n_val]] = True
        test_mask = torch.zeros(y.shape[0], dtype=torch.bool)
        test_mask[idx[n_train + n_val:]] = True

        data.train_mask = train_mask
        data.val_mask = val_mask
        data.test_mask = test_mask

        if self.pre_transform is not None:
            data = self.pre_transform(data)

        data, slices = self.collate([data])
        torch.save((data, slices), self.processed_paths[0])
