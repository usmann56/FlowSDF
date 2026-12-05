from types import SimpleNamespace
from torch.utils.data.dataloader import DataLoader
import yaml
import json 
from os.path import join, isfile

from datasets.transform_factory import inv_normalize, transform_factory
from datasets.monuseg_dataset import MoNuSegDataset
from datasets.glas_dataset import GlaSDataset

def config_dl(cfg):
    if cfg.general.modality == 'monuseg':
        DatasetType = MoNuSegDataset
        stats = {'mean': 0., 'std': 1.}

    elif cfg.general.modality in ('glas', 'isic'):
        # ISIC 2018 / PH2: whole fixed-size images with flips, same as GlaS (see preprocess_isic.py)
        DatasetType = GlaSDataset
        stats = {'mean': 0., 'std': 1.}
        
    else:
        raise ValueError('Unknown modality %s specified!' % cfg.general.modality)

    train_dataset   = DatasetType(cfg.general.data_path, f'{cfg.general.data_path}/{cfg.general.csv_train}', cfg=cfg.general, batch_size=cfg.general.batch_size)
    test_dataset    = DatasetType(cfg.general.data_path, f'{cfg.general.data_path}/{cfg.general.csv_test}', cfg=cfg.general, batch_size=cfg.inference.n_samples, test_mode=True)    

    # persistent workers: with only ~2 batches per epoch, re-spawning workers every epoch would cost more than it saves
    # fork: the transforms are local closures, which other start methods (default from Python 3.14) cannot pickle
    num_workers = getattr(cfg.general, 'num_workers', 0)
    train_dataloader     = DataLoader(train_dataset, batch_size=cfg.general.batch_size, shuffle=True, drop_last=True,
                                      num_workers=num_workers, persistent_workers=num_workers > 0, pin_memory=True,
                                      multiprocessing_context='fork' if num_workers > 0 else None)
    test_dataloader      = DataLoader(test_dataset, batch_size=cfg.inference.n_samples, shuffle=True, drop_last=False) # TODO: True/False

    dbdict = {"train_dl": train_dataloader, "test_dl": test_dataloader}
        
    train_dl, test_dl = dbdict["train_dl"], dbdict["test_dl"]
    tfdict = transform_factory(cfg.general)
    T_train, T_test = tfdict["train"](stats["mean"], stats["std"]), tfdict["test"](
        stats["mean"], stats["std"]
    )
    train_dl.dataset.transform, test_dl.dataset.transform = T_train, T_test
    train_dl.inv_normalize, test_dl.inv_normalize = inv_normalize(
        stats["mean"], stats["std"]
    ), inv_normalize(stats["mean"], stats["std"])

    return train_dl, test_dl
