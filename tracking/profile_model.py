import os
import sys
from os.path import join, isdir, abspath, dirname

prj_path = os.path.join(os.path.dirname(__file__), '..')
if prj_path not in sys.path:
    sys.path.append(prj_path)

import argparse
import torch
import cv2
from thop import profile
from thop.utils import clever_format
import time
import importlib
import numpy as np
from lib.train.data.processing_utils import sample_target, transform_image_to_crop
from lib.test.tracker.data_utils import Preprocessor
from lib.utils.ce_utils import generate_mask_cond

def parse_args():
    """
    args for training.
    """
    parser = argparse.ArgumentParser(description='Parse args for training')
    # for train
    parser.add_argument('--script', type=str, default='hotrack_residual_ce_fusion',
                        choices=['hotrack', 'hotrack_residual', 'hotrack_residual_ce', 'hotrack_residual_ce_fusion'],
                        help='training script name')
    # parser.add_argument('--config', type=str, default='fastitpn_b224_16x2_ep5_4datasets_newres_steplr_nosep_twoadd', help='yaml configure file name')
    # parser.add_argument('--config', type=str, default='fastitpn_b224_16x2_ep5_4datasets_newres_steplr_nosep_ce_twoadd', help='yaml configure file name')
    parser.add_argument('--config', type=str, default='debug_lorar32_threedatasets_ce_fusion_loc3', help='yaml configure file name')
    # parser.add_argument('--config', type=str, default='debug_lorar32_s224_3datasets', help='yaml configure file name')
    # parser.add_argument('--config', type=str, default='c', help='yaml configure file name')
    args = parser.parse_args()

    return args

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

def evaluate_vit(model, template_list, search_list, template_anno_list):
    '''Speed Test'''
    macs1, params1 = profile(model, inputs=(template_list, search_list, template_anno_list),
                             custom_ops=None, verbose=False)
    macs, params = clever_format([macs1, params1], "%.3f")
    print('overall macs is ', macs)
    print('overall params is ', params)

    T_w = 500
    T_t = 1000
    print("testing speed ...")
    torch.cuda.synchronize()
    with torch.no_grad():
        # overall
        for i in range(T_w):
            _ = model( template_list, search_list, template_anno_list)
        start = time.time()
        for i in range(T_t):
            _ = model( template_list, search_list, template_anno_list)
        torch.cuda.synchronize()
        end = time.time()
        avg_lat = (end - start) / T_t
        print("The average overall latency is %.2f ms" % (avg_lat * 1000))
        print("FPS is %.2f fps" % (1. / avg_lat))

def evaluate_vit_ce(model, template_list, search_list, template_anno_list, ce_template_mask, ce_keep_rate):
    '''Speed Test'''
    macs1, params1 = profile(model, inputs=(template_list, search_list, template_anno_list, ce_template_mask, ce_keep_rate),
                             custom_ops=None, verbose=False)
    macs, params = clever_format([macs1, params1], "%.3f")
    print('overall macs is ', macs)
    print('overall params is ', params)

    T_w = 500
    T_t = 1000
    print("testing speed ...")
    torch.cuda.synchronize()
    with torch.no_grad():
        # overall
        for i in range(T_w):
            _ = model( template_list, search_list, template_anno_list, ce_template_mask, ce_keep_rate)
        start = time.time()
        for i in range(T_t):
            _ = model( template_list, search_list, template_anno_list, ce_template_mask, ce_keep_rate)
        torch.cuda.synchronize()
        end = time.time()
        avg_lat = (end - start) / T_t
        print("The average overall latency is %.2f ms" % (avg_lat * 1000))
        print("FPS is %.2f fps" % (1. / avg_lat))
        # for i in range(T_w):
        #     _ = model(template, search)
        # start = time.time()
        # for i in range(T_t):
        #     _ = model(template, search)
        # end = time.time()
        # avg_lat = (end - start) / T_t
        # print("The average backbone latency is %.2f ms" % (avg_lat * 1000))


def get_data(cfg):
    preprocessor = Preprocessor()
    RGB_gt = np.genfromtxt(join('/home/lz/PycharmProjects/dev/HOTrack/assets', 'groundtruth_rect.txt'), delimiter=",")[:, :4] / 5  # x,y,w,h
    template_idx = 6
    search_idx = 54
    template_anno = RGB_gt[template_idx].tolist()
    search_anno = RGB_gt[search_idx].tolist()
    template_image = np.ascontiguousarray(X2Cube(cv2.imread('/home/lz/PycharmProjects/dev/HOTrack/assets/0007.tif', -1), B=(5, 5), skip=(5, 5), bandNumber=25))[:, :, :24]
    search_image = np.ascontiguousarray(X2Cube(cv2.imread('/home/lz/PycharmProjects/dev/HOTrack/assets/0055.tif', -1), B=(5, 5), skip=(5, 5), bandNumber=25))[:, :, :24]

    z_patch_arr, resize_factor = sample_target(template_image ,template_anno, cfg.TEST.TEMPLATE_FACTOR, output_sz=cfg.TEST.TEMPLATE_SIZE)
    template = preprocessor.process(z_patch_arr)
    template_list = template
    ce_template_mask = generate_mask_cond(cfg, 1, device)
    ce_keep_rate = 0.7
    prev_box_crop = transform_image_to_crop(torch.tensor(template_anno),
                                            torch.tensor(template_anno),
                                            resize_factor,
                                            torch.Tensor([cfg.TEST.TEMPLATE_SIZE, cfg.TEST.TEMPLATE_SIZE]),
                                            normalize=True)
    template_anno_list = prev_box_crop.to(template.device).unsqueeze(0)

    x_patch_arr, resize_factor = sample_target(search_image, search_anno, cfg.TEST.SEARCH_FACTOR, output_sz=cfg.TEST.SEARCH_SIZE)  # (x1, y1, w, h)
    search = preprocessor.process(x_patch_arr)
    search_list = search

    return template_list, search_list, template_anno_list, ce_template_mask, ce_keep_rate


if __name__ == "__main__":
    device = "cuda:1"
    torch.cuda.set_device(device)
    # Compute the Flops and Params of our STARK-S model
    args = parse_args()
    '''update cfg'''
    yaml_fname = '/home/lz/PycharmProjects/dev/HOTrack/experiments/%s/%s.yaml' % (args.script, args.config)
    config_module = importlib.import_module('lib.config.%s.config' % args.script)
    cfg = config_module.cfg
    config_module.update_config_from_file(yaml_fname)
    '''set some values'''
    template_list, search_list, template_anno_list, ce_template_mask, ce_keep_rate = get_data(cfg)

    if args.script == "hotrack_residual":
        model_module = importlib.import_module('lib.models')
        model_constructor = model_module.build_hotrack_res_eval
        model = model_constructor(cfg, training=False)
        if 's224' in args.config:
            model.load_state_dict(torch.load("/home/lz/PycharmProjects/dev/HOTrack/output/debug_lorar32_s224_3datasets/HOTrack_ep0001.pth.tar", map_location='cpu')['net'], strict=True)
        elif 't224' in args.config:
            model.load_state_dict(torch.load("/home/lz/PycharmProjects/dev/HOTrack/output/debug_lorar32_t224_3datasets/HOTrack_ep0001.pth.tar", map_location='cpu')['net'], strict=True)
        else:
            model.load_state_dict(torch.load("/home/lz/PycharmProjects/dev/HOTrack/output/debug_lorar32_hot23/HOTrack_ep0001.pth.tar", map_location='cpu')['net'], strict=True)
        # get the template and search
        model = model.to(device)
        evaluate_vit(model, template_list, search_list, template_anno_list)

    elif args.script == "hotrack_residual_ce":
        model_module = importlib.import_module('lib.models')
        model_constructor = model_module.build_hotrack_res_ce_eval
        model = model_constructor(cfg, training=False)
        # get the template and search
        model = model.to(device)
        evaluate_vit_ce(model, template_list, search_list, template_anno_list, ce_template_mask, ce_keep_rate)

    elif args.script == "hotrack_residual_ce_fusion":
        model_module = importlib.import_module('lib.models')
        model_constructor = model_module.build_hotrack_res_ce_fusion_eval
        model = model_constructor(cfg, training=False)
        # get the template and search
        model = model.to(device)
        evaluate_vit_ce(model, [template_list], [search_list], [template_anno_list], ce_template_mask, ce_keep_rate)

    else:
        raise NotImplementedError
