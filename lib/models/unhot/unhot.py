"""
Goten Model
"""
import os
import torch
import math
from torch import nn
import torch.nn.functional as F
from lib.models.unhot.encoder import build_encoder
from lib.models.unhot.decoder import build_decoder
from lib.utils.box_ops import box_xyxy_to_cxcywh
from lib.models.lora.apply import find_all_frozen_nn_linear_names, apply_lora
from lib.models.lora.merge import lora_merge_state_dict

class UnHOT(nn.Module):
    """ This is the base class for Goten """
    def __init__(self, encoder, decoder, num_frames, num_template, decoder_type,
                 lora_r: int, lora_alpha: float, lora_dropout: float, use_rslora: bool = False, training=False):
        """ Initializes the model.
        Parameters:
            encoder: torch module of the encoder to be used. See encoder.py
            decoder: torch module of the decoder architecture. See decoder.py
        """
        super().__init__()
        self.encoder = encoder
        self.decoder_type = decoder_type

        self.num_patch_x = self.encoder.body.num_patches_search
        self.num_patch_z = self.encoder.body.num_patches_template
        self.fx_sz = int(math.sqrt(self.num_patch_x))
        self.fz_sz = int(math.sqrt(self.num_patch_z))

        self.decoder = decoder

        self.num_frames = num_frames
        self.num_template = num_template
        self.training = training
        if self.training:
            # ------------------ LoRA ------------------- #
            self.lora_alpha = lora_alpha
            self.use_rslora = use_rslora
            # has freezon the parameters by `cfg.TRAIN.FREEZE_BACKBONE = True`
            for p_name, param in self.named_parameters():
                if "residual_block" in p_name:
                    continue
                else:
                    param.requires_grad = False

            for i_layer, block in enumerate(self.encoder.body.blocks[-self.encoder.body.num_main_blocks:]):
                linear_names = find_all_frozen_nn_linear_names(block)
                apply_lora(block, linear_names, lora_r, lora_alpha, lora_dropout, use_rslora)

    def forward(self, template_list=None, search_list=None, template_anno_list=None,
                feature=None, mode="encoder"):
        """
        image_list: list of template and search images, template images should precede search images
        xz: feature from encoder
        seq: input sequence of the decoder
        mode: encoder or decoder.
        """
        if mode == "encoder":
            return self.forward_encoder(template_list, search_list, template_anno_list)
        elif mode == "decoder":
            return self.forward_decoder(feature)
        else:
            raise ValueError

    def forward_track(self, template_list=None, search_list=None, template_anno_list=None):
        return self.forward_decoder(self.forward_encoder(template_list, search_list, template_anno_list))

    def forward_encoder(self, template_list, search_list, template_anno_list):
        # Forward the encoder
        xz = self.encoder(template_list, search_list, template_anno_list)
        return xz

    def forward_decoder(self, feature, gt_score_map=None):

        feature = feature[0]
        feature = feature[:,0:self.num_patch_x] + feature[:,self.num_patch_x:2*self.num_patch_x] # (B, HW, C)
        bs, HW, C = feature.size()
        if self.decoder_type in ['CORNER', 'CENTER']:
            feature = feature.permute((0, 2, 1)).contiguous()
            feature = feature.view(bs, C, self.fx_sz, self.fx_sz)
        if self.decoder_type == "CORNER":
            # run the corner head
            pred_box, score_map = self.decoder(feature, True)
            outputs_coord = box_xyxy_to_cxcywh(pred_box)
            outputs_coord_new = outputs_coord.view(bs, 1, 4)
            out = {'pred_boxes': outputs_coord_new,
                   'score_map': score_map,
                   }
            return out

        elif self.decoder_type == "CENTER":
            # run the center head
            score_map_ctr, bbox, size_map, offset_map = self.decoder(feature, gt_score_map)
            outputs_coord = bbox
            outputs_coord_new = outputs_coord.view(bs, 1, 4)
            out = {'pred_boxes': outputs_coord_new,
                   'score_map': score_map_ctr,
                   'size_map': size_map,
                   'offset_map': offset_map}
            return out
        elif self.decoder_type == "MLP":
            # run the mlp head
            score_map, bbox, offset_map = self.decoder(feature, gt_score_map)
            outputs_coord = bbox
            outputs_coord_new = outputs_coord.view(bs, 1, 4)
            out = {'pred_boxes': outputs_coord_new,
                   'score_map': score_map,
                   'offset_map': offset_map}
            return out
        else:
            raise NotImplementedError

    def state_dict(self, **kwargs):
        state_dict = super().state_dict(**kwargs)
        prefix = kwargs.get('prefix', '')
        # for key in list(state_dict.keys()):
        #     if not self.get_parameter(key[len(prefix):]).requires_grad:
        #         state_dict.pop(key)  # only return trainable params
        if self.lora_alpha != 1.:
            state_dict[prefix + 'lora_alpha'] = torch.as_tensor(self.lora_alpha)
            state_dict[prefix + 'use_rslora'] = torch.as_tensor(self.use_rslora)
        return state_dict

    def load_state_dict(self, state_dict, **kwargs):
        state_dict = lora_merge_state_dict(self, state_dict)
        # if 'lora_alpha' in state_dict:
        #     del state_dict['lora_alpha']
        #     del state_dict['use_rslora']
        print(f"Finish merging lora parameters!")
        return super().load_state_dict(state_dict, **kwargs)

def build_unhot(cfg, training=True):
    encoder = build_encoder(cfg, pretrained=False)   # when build, have frozen encoder's parameters
    decoder = build_decoder(cfg, encoder)
    model = UnHOT(
        encoder,
        decoder,
        num_frames=cfg.DATA.SEARCH.NUMBER,
        num_template=cfg.DATA.TEMPLATE.NUMBER,
        decoder_type=cfg.MODEL.HEAD.TYPE,
        lora_r=cfg.MODEL.LORA.LORA_R,
        lora_alpha=cfg.MODEL.LORA.LORA_ALPHA,
        lora_dropout=cfg.MODEL.LORA.LORA_DROPOUT,
        use_rslora=cfg.MODEL.LORA.USE_RSLORA,
        training=training,
    )

    if training:
        prj_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../'))
        pretrained_model = os.path.join(prj_dir, 'pretrained_models', cfg.MODEL.PRETRAIN_FILE)
        checkpoint = torch.load(pretrained_model, map_location="cpu")
        if 'net' in checkpoint:
            checkpoint = checkpoint['net']
        for k in list(checkpoint.keys()):
            if any(i in k for i in ['attn.q_proj', 'attn.k_proj', 'attn.v_proj', 'attn.proj', 'mlp.w1', 'mlp.w2', 'mlp.w3']):
                new_k = '.'.join(k.split('.')[:-1] + ['linear', k.split('.')[-1]])
                checkpoint[new_k] = checkpoint[k]
                del checkpoint[k]
        missing_keys, unexpected_keys = model.load_state_dict(checkpoint, strict=False)
        print('Load pretrained model from: ' + cfg.MODEL.PRETRAIN_FILE)
        print('Load pretrained model missing_keys: ', missing_keys)
        print('Load pretrained model unexpected_keys: ', unexpected_keys)

    return model

