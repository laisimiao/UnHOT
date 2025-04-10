import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import cv2
import sys
from os.path import join, isdir, abspath, dirname
import numpy as np
import argparse
from datetime import timedelta

prj = join(dirname(__file__), '..')
if prj not in sys.path:
    sys.path.append(prj)

from lib.test.tracker.unhot import UnHOT
import lib.test.parameter.unhot as rgb_params


import multiprocessing
import torch
import time
from glob import glob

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

def genConfig(seq_path, set_type):
    if set_type == 'HOTC' or set_type == 'HOTC_3band':
        RGB_img_list = sorted(glob(join(seq_path, 'HSI', '*.png')))
        RGB_gt = np.genfromtxt(join(seq_path, 'HSI', 'groundtruth_rect.txt'), delimiter="\t")[:, :4]

    elif set_type == 'IMEC' or set_type == 'IMEC_3band':
        RGB_img_list = sorted(glob(join(seq_path, 'imgs', '*.tif')))
        RGB_gt = np.genfromtxt(join(seq_path, 'groundtruth_rect.txt'), delimiter=",")[:, :4] / 5  # x,y,w,h

    elif set_type == 'HOT23VAL' or set_type == 'HOT23VAL_3band':
        RGB_img_list = sorted(glob(join(seq_path, '*.png')))
        RGB_gt = np.genfromtxt(join(seq_path, 'groundtruth_rect.txt'), delimiter="\t")[:, :4]

    elif set_type == "HOT24VAL" or set_type == 'HOT24VAL_3band':
        RGB_img_list = sorted(glob(join(seq_path, '*.png')))
        RGB_gt = np.genfromtxt(join(seq_path, 'groundtruth_rect.txt'), delimiter="\t")[:, :4]
    else:
        raise ValueError

    return RGB_img_list, RGB_gt


def run_sequence(seq_name, seq_home, dataset_name, yaml_name, num_gpu=1, epoch=300, debug=0, script_name='prompt'):
    if dataset_name in ['HOT23VAL', 'HOT24VAL']:
        seq_txt = seq_name
    else:
        seq_txt = seq_name
    save_name = '{}_runep{}'.format(yaml_name, epoch)
    # save_name = '{}'.format(yaml_name)
    save_path = f'./results/{dataset_name}/' + save_name + '/' + seq_txt + '.txt'
    save_folder = f'./results/{dataset_name}/' + save_name
    if not os.path.exists(save_folder) and not debug:
        os.makedirs(save_folder)
    if os.path.exists(save_path) and not debug:
        print(f'-1 {seq_name}')
        return
    try:
        worker_name = multiprocessing.current_process().name
        worker_id = int(worker_name[worker_name.find('-') + 1:]) - 1
        gpu_id = worker_id % num_gpu
        torch.cuda.set_device(gpu_id)
    except:
        pass

    if script_name == 'unhot':
        params = rgb_params.parameters(yaml_name, epoch)
        params.debug = 0
        hotrack = UnHOT(params, dataset_name)  # "GTOT" # dataset_name
        tracker = HOTrack(tracker=hotrack)

    seq_path = seq_home + '/' + "/".join(seq_name.split('-'))

    print('——————————Process sequence: ' + seq_name + '——————————————')
    RGB_img_list, RGB_gt = genConfig(seq_path, dataset_name)
    if len(RGB_img_list) == len(RGB_gt):
        result = np.zeros_like(RGB_gt)
    else:
        result = np.zeros((len(RGB_img_list), 4), dtype=RGB_gt.dtype)
    result[0] = np.copy(RGB_gt[0])
    toc = 0
    for frame_idx, rgb_path in enumerate(RGB_img_list):
        tic = cv2.getTickCount()
        frame = cv2.imread(rgb_path, -1)
        if dataset_name == 'HOTC':
            image = np.ascontiguousarray(X2Cube(frame, B=(4, 4), skip=(4, 4), bandNumber=16))[:, :, :15]
            new_shape = (*image.shape[:2], 24 - image.shape[2])
            zero_array = np.zeros(new_shape, dtype=image.dtype)
            image = np.concatenate([image, zero_array], axis=2)
        elif dataset_name == 'HOTC_3band':
            image = np.ascontiguousarray(X2Cube(frame, B=(4, 4), skip=(4, 4), bandNumber=16))[:, :, :3]
        elif dataset_name == "IMEC":
            image = np.ascontiguousarray(X2Cube(frame, B=(5, 5), skip=(5, 5), bandNumber=25))[:, :, :24]
        elif dataset_name == "IMEC_3band":
            image = np.ascontiguousarray(X2Cube(frame, B=(5, 5), skip=(5, 5), bandNumber=25))[:, :, :3]
        elif dataset_name == 'HOT23VAL':
            if seq_name.startswith("rednir") or seq_name.startswith("vis"):
                image = np.ascontiguousarray(X2Cube(frame, B=(4, 4), skip=(4, 4), bandNumber=16))[:, :, :15]
                new_shape = (*image.shape[:2], 24 - image.shape[2])
                zero_array = np.zeros(new_shape, dtype=image.dtype)
                image = np.concatenate([image, zero_array], axis=2)
            else:
                image = np.ascontiguousarray(X2Cube(frame, B=(5, 5), skip=(5, 5), bandNumber=25))[:, :, :24]
        elif dataset_name == 'HOT23VAL_3band':
            if seq_name.startswith("rednir") or seq_name.startswith("vis"):
                image = np.ascontiguousarray(X2Cube(frame, B=(4, 4), skip=(4, 4), bandNumber=16))[:, :, :3]
            else:
                image = np.ascontiguousarray(X2Cube(frame, B=(5, 5), skip=(5, 5), bandNumber=25))[:, :, :3]
        elif dataset_name == "HOT24VAL":
            if seq_name.startswith("rednir") or seq_name.startswith("vis"):
                image = np.ascontiguousarray(X2Cube(frame, B=(4, 4), skip=(4, 4), bandNumber=16))[:, :, :15]
                new_shape = (*image.shape[:2], 24 - image.shape[2])
                zero_array = np.zeros(new_shape, dtype=image.dtype)
                image = np.concatenate([image, zero_array], axis=2)
            else:
                image = np.ascontiguousarray(X2Cube(frame, B=(5, 5), skip=(5, 5), bandNumber=25))[:, :, :24]
        elif dataset_name == 'HOT24VAL_3band':
            if seq_name.startswith("rednir") or seq_name.startswith("vis"):
                image = np.ascontiguousarray(X2Cube(frame, B=(4, 4), skip=(4, 4), bandNumber=16))[:, :, :3]
            else:
                image = np.ascontiguousarray(X2Cube(frame, B=(5, 5), skip=(5, 5), bandNumber=25))[:, :, :3]
        else:
            raise ValueError

        if frame_idx == 0:
            # initialization
            tracker.initialize(image, RGB_gt[0].tolist())  # xywh
        elif frame_idx > 0:
            # track
            region, confidence = tracker.track(image)  # xywh
            result[frame_idx] = np.array(region)

        # visualization
        if debug and frame_idx > 0:
            image_BGR = cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2BGR)
            x1, y1, w, h = region
            cv2.rectangle(image_BGR, (int(x1), int(y1)), (int(x1 + w), int(y1 + h)), color=(0, 0, 255), thickness=2)
            cv2.putText(image_BGR, str(confidence), (40, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.imshow('debug', image_BGR)
            cv2.waitKey(0)

        toc += cv2.getTickCount() - tic
    toc /= cv2.getTickFrequency()
    if not debug:
        if dataset_name == 'IMEC' or dataset_name == 'IMEC_3band':
            np.savetxt(save_path, result * 5, delimiter=',', fmt="%.2f")
        else:
            np.savetxt(save_path, result, delimiter=',', fmt="%.2f")
    print('{} , fps:{}'.format(seq_name, frame_idx / toc))


class HOTrack(object):
    def __init__(self, tracker):
        self.tracker = tracker

    def initialize(self, image, region):
        self.H, self.W, _ = image.shape
        gt_bbox_np = np.array(region).astype(np.float32)

        init_info = {'init_bbox': list(gt_bbox_np)}  # input must be (x,y,w,h)
        self.tracker.initialize(image, init_info)

    def track(self, img_RGB):
        '''TRACK'''
        outputs = self.tracker.track(img_RGB)
        pred_bbox = outputs['target_bbox']
        confidence = outputs['best_score'] if 'best_score' in outputs else 1.0
        return pred_bbox, confidence


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run tracker on HSI dataset.')
    parser.add_argument('--script_name', type=str, default='unhot', help='Name of tracking method(hotrack).')
    parser.add_argument('--yaml_name', type=str, default='base224_3datasets', help='Name of tracking method.')
    parser.add_argument('--dataset_name', type=str, default='HOTC', help='Name of dataset (HOTC, IMEC, HOT23VAL, HOT24VAL).')
    parser.add_argument('--threads', default=4, type=int, help='Number of threads')
    parser.add_argument('--num_gpus', default=torch.cuda.device_count(), type=int, help='Number of gpus')
    parser.add_argument('--epoch', default=1, type=int, help='epochs of ckpt')
    parser.add_argument('--mode', default='parallel', type=str, help='sequential or parallel')
    parser.add_argument('--debug', default=0, type=int, help='to vis tracking results')
    parser.add_argument('--video', default='', type=str, help='specific video name')
    args = parser.parse_args()

    yaml_name = args.yaml_name
    dataset_name = args.dataset_name
    # path initialization
    seq_list = None
    if dataset_name == 'HOTC' or dataset_name == 'HOTC_3band':
        seq_home = '/media/lz/T9/HOT_Datasets/HOTC/test'
        seq_list = [f for f in os.listdir(seq_home) if isdir(join(seq_home, f))]
        seq_list.sort()
    elif dataset_name == 'IMEC' or dataset_name == 'IMEC_3band':
        seq_home = '/media/lz/T9/HOT_Datasets/IMEC25Dataset/test'
        seq_list = [f for f in os.listdir(seq_home) if isdir(join(seq_home, f))]
        seq_list.sort()
    elif dataset_name == 'HOT23VAL' or dataset_name == 'HOT23VAL_3band':
        seq_home = '/media/lz/T9/HOT_Datasets/HOT2023/validation'
        splits = ["nir", "rednir", "vis"]
        seq_list = []
        for split in splits:
            seq_list += [f"{split}-{f}" for f in os.listdir(join(seq_home, split)) if isdir(join(seq_home, split, f))]
        seq_list.sort()
    elif dataset_name == 'HOT24VAL' or dataset_name == 'HOT24VAL_3band':
        seq_home = '/media/lz/T9/HOT_Datasets/HOT2024/validation'
        splits = ["nir", "rednir", "vis"]
        seq_list = []
        for split in splits:
            seq_list += [f"{split}-{f}" for f in os.listdir(join(seq_home, split)) if isdir(join(seq_home, split, f))]
        seq_list.sort()
    else:
        raise ValueError("Error dataset!")

    start = time.time()
    if args.mode == 'parallel':
        sequence_list = [
            (s, seq_home, dataset_name, args.yaml_name, args.num_gpus, args.epoch, args.debug, args.script_name) for s
            in seq_list]
        multiprocessing.set_start_method('spawn', force=True)
        with multiprocessing.Pool(processes=args.threads) as pool:
            pool.starmap(run_sequence, sequence_list)
    else:
        seq_list = [args.video] if args.video != '' else seq_list
        sequence_list = [
            (s, seq_home, dataset_name, args.yaml_name, args.num_gpus, args.epoch, args.debug, args.script_name) for s
            in seq_list]
        for seqlist in sequence_list:
            run_sequence(*seqlist)
    print(f"Totally cost {time.time() - start} seconds!")