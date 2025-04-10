import os
from os.path import join, isdir
import os.path
import torch
import cv2
import numpy as np
import random
from glob import glob
from collections import OrderedDict
from .base_video_dataset import BaseVideoDataset
from lib.train.data import jpeg4py_loader
from lib.train.admin import env_settings


def X2Cube(img, B=[4, 4], skip=[4, 4], bandNumber=16):
    # Parameters
    M, N = img.shape
    col_extent = N - B[1] + 1
    row_extent = M - B[0] + 1
    # Get Starting block indices
    start_idx = np.arange(B[0])[:, None] * N + np.arange(B[1])
    # Generate Depth indeces
    didx = M * N * np.arange(1)
    start_idx = (didx[:, None] + start_idx.ravel()).reshape((-1, B[0], B[1]))
    # Get offsetted indices across the height and width of input array
    offset_idx = np.arange(row_extent)[:, None] * N + np.arange(col_extent)
    # Get all actual indices & index into input array for final output
    out = np.take(img, start_idx.ravel()[:, None] + offset_idx[::skip[0], ::skip[1]].ravel())
    out = np.transpose(out)
    DataCube = out.reshape(M // B[0], N // B[1], bandNumber)

    hsi_min = np.min(DataCube, axis=(0, 1), keepdims=True)
    hsi_max = np.max(DataCube, axis=(0, 1), keepdims=True)
    hsi_normed = (DataCube - hsi_min) / ((hsi_max - hsi_min) + 1e-6) * 255
    hsi_normed = hsi_normed.astype(np.uint8)
    return hsi_normed

class HOT2024_3band(BaseVideoDataset):
    """ HOT2024 dataset.
    """

    def __init__(self, root=None, image_loader=jpeg4py_loader, split='train', spectral='all', data_fraction=None):
        """
        args:
            root - path to the lasot dataset.
            image_loader (jpeg4py_loader) -  The function to read the images. jpeg4py (https://github.com/ajkxyz/jpeg4py)
                                            is used by default.
            vid_ids - List containing the ids of the videos (1 - 20) used for training. If vid_ids = [1, 3, 5], then the
                    videos with subscripts -1, -3, and -5 from each class will be used for training.
            split - If split='train', the official train split (protocol-II) is used for training. Note: Only one of
                    vid_ids or split option can be used at a time.
            data_fraction - Fraction of dataset to be used. The complete dataset is used by default
        """
        root = env_settings().hot2024_dir if root is None else root
        assert split in ['training', 'validation'], 'Only support training or validation split in HOT2024, got {}'.format(split)
        assert spectral in ['all', 'vis', 'nir', 'rdnir'], 'Only support all,vis,nir,rednir spectral in HOT2024, got {}'.format(spectral)
        root = join(root, split)
        self.spectral = spectral
        super().__init__('HOT2024_3band', root, image_loader)

        self.sequence_list = self._build_sequence_list()

        if data_fraction is not None:
            self.sequence_list = random.sample(self.sequence_list, int(len(self.sequence_list)*data_fraction))

    def _build_sequence_list(self):
        if self.spectral == "all":
            splits = ["nir", "rednir", "vis"]
        elif self.spectral == "vis":
            splits = ["vis"]
        elif self.spectral == "rednir":
            splits = ["rednir"]
        elif self.spectral == "nir":
            splits = ["nir"]
        else:
            raise ValueError(f"No such {self.spectral} in HOT2023.")

        sequence_list = []
        for split in splits:
            sequence_list += [f"{split}/{f}" for f in os.listdir(join(self.root, split)) if isdir(join(self.root, split, f))]
        sequence_list.sort()
        return sequence_list

    def get_name(self):
        return 'hot2024'

    def get_num_sequences(self):
        return len(self.sequence_list)

    def _read_bb_anno(self, seq_path):
        gt = np.genfromtxt(join(seq_path, 'groundtruth_rect.txt'), delimiter="\t")[:, :4]  # x,y,w,h
        return torch.tensor(gt)

    def _get_sequence_path(self, seq_id):
        seq_name = self.sequence_list[seq_id]
        return os.path.join(self.root, seq_name)

    def get_sequence_info(self, seq_id):
        seq_path = self._get_sequence_path(seq_id)
        bbox = self._read_bb_anno(seq_path)

        valid = (bbox[:, 2] > 0) & (bbox[:, 3] > 0)
        visible = valid.clone().byte()

        return {'bbox': bbox, 'valid': valid, 'visible': visible}

    def _get_frame_path(self, seq_path, frame_id):
        img_list = sorted(glob(join(seq_path, '*.png')))
        filename = img_list[frame_id]
        return filename

    def _get_frame(self, seq_path, frame_id, split):
        frame_path = self._get_frame_path(seq_path, frame_id)
        frame = cv2.imread(frame_path, -1)
        if split == "vis" or split == "rednir":
            frame = np.ascontiguousarray(X2Cube(frame, B=(4, 4), skip=(4, 4), bandNumber=16))[:,:,:3]
            # new_shape = (*frame.shape[:2], 24-frame.shape[2])
            # zero_array = np.zeros(new_shape, dtype=frame.dtype)
            # frame = np.concatenate([frame, zero_array], axis=2)
        elif split == "nir":
            frame = np.ascontiguousarray(X2Cube(frame, B=(5, 5), skip=(5, 5), bandNumber=25))[:,:,:3]
        else:
            raise ValueError(f"HOT2024 has only rednir,nir,vis bands, now get {split}")
        return frame

    def get_frames(self, seq_id, frame_ids, anno=None):
        seq_path = self._get_sequence_path(seq_id)
        split = seq_path.split('/')[-2]  # 'rednir', 'nir, 'vis'

        frame_list = [self._get_frame(seq_path, f_id, split) for f_id in frame_ids]

        if anno is None:
            anno = self.get_sequence_info(seq_id)

        anno_frames = {}
        for key, value in anno.items():
            anno_frames[key] = [value[f_id, ...].clone() for f_id in frame_ids]

        # anno_frames["padding"] = np.asarray(padding_list)

        object_meta = OrderedDict({'object_class_name': None,
                                   'motion_class': None,
                                   'major_class': None,
                                   'root_class': None,
                                   'motion_adverb': None})

        return frame_list, anno_frames, object_meta
