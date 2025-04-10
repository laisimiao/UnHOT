from . import BaseActor
from lib.utils.misc import NestedTensor
from lib.utils.box_ops import box_cxcywh_to_xyxy, box_xywh_to_xyxy
import torch
from lib.utils.merge import merge_template_search
from ...utils.heapmap_utils import generate_heatmap
# from ...utils.ce_utils import generate_mask_cond, adjust_keep_rate


class HOTrackActor(BaseActor):
    """ Actor for training OSTrack models """

    def __init__(self, net, objective, loss_weight, settings, cfg=None):
        super().__init__(net, objective)
        self.loss_weight = loss_weight
        self.settings = settings
        self.bs = self.settings.batchsize  # batch size
        self.cfg = cfg

    def __call__(self, data):
        """
        args:
            data - The input data, should contain the fields 'template', 'search', 'gt_bbox'.
            template_images: (N_t, batch, 3, H, W)
            search_images: (N_s, batch, 3, H, W)
        returns:
            loss    - the training loss
            status  -  dict containing detailed losses
        """
        # padding_data = {}
        # unpadding_data = {}
        # padding = data["padding_list"].view(-1)  # (n*b,)
        # for k in ["search_images", "template_images", "template_anno"]:
        #     padding_data[k] = data[k].view(-1, *data[k].shape[2:])[padding==1][:, :15]
        #     unpadding_data[k] = data[k].view(-1, *data[k].shape[2:])[padding==0]
        #     del data[k]
        #
        # padding_gt = data['search_anno'].view(-1, *data['search_anno'].shape[2:])[padding==1]
        # unpadding_gt = data['search_anno'].view(-1, *data['search_anno'].shape[2:])[padding==0]
        # data['search_anno'] = torch.cat([padding_gt, unpadding_gt], dim=0).view(-1, self.bs, *data['search_anno'].shape[2:])
        # # import ipdb;ipdb.set_trace()
        # # forward pass
        # padding_out_dict = self.forward_pass(padding_data) if len(padding_data["search_images"])>0 else None
        # unpadding_out_dict = self.forward_pass(unpadding_data) if len(unpadding_data["search_images"])>0 else None
        #
        # if padding_out_dict is not None and unpadding_out_dict is not None:
        #     assert padding_out_dict.keys() == unpadding_out_dict.keys(), "Two dicts have different keys"
        #     out_dict = {k: torch.cat([padding_out_dict[k], unpadding_out_dict[k]], dim=0) for k in padding_out_dict}
        # else:
        #     out_dict = unpadding_out_dict if padding_out_dict is None else padding_out_dict
        for k in ["search_images", "template_images", "template_anno"]:
            data[k] = data[k].view(-1, *data[k].shape[2:])

        out_dict = self.forward_pass(data)

        # compute losses
        loss, status = self.compute_losses(out_dict, data)

        return loss, status

    def forward_pass(self, data):
        # b = data['search_images'].shape[1]  # n,b,c,h,w
        search_list = data['search_images'].split(self.bs, dim=0)  # (n*b, c, h, w)
        template_list = data['template_images'].split(self.bs, dim=0)
        template_anno_list = data['template_anno'].split(self.bs, dim=0)
        enc_opt = self.net(template_list=template_list, search_list=search_list, template_anno_list=template_anno_list,
                           mode='encoder')  # forward the encoder
        outputs = self.net(feature=enc_opt, mode="decoder")
        out_dict = outputs

        return out_dict

    def compute_losses(self, pred_dict, gt_dict, return_status=True):
        # gt gaussian map
        gt_bbox = gt_dict['search_anno'][-1]  # (Ns, batch, 4) (x1,y1,w,h) -> (batch, 4)
        gt_gaussian_maps = generate_heatmap(gt_dict['search_anno'], self.cfg.DATA.SEARCH.SIZE, 16)  # self.cfg.MODEL.BACKBONE.STRIDE
        gt_gaussian_maps = gt_gaussian_maps[-1].unsqueeze(1)

        # Get boxes
        pred_boxes = pred_dict['pred_boxes']
        if torch.isnan(pred_boxes).any():
            raise ValueError("Network outputs is NAN! Stop Training")
        num_queries = pred_boxes.size(1)
        pred_boxes_vec = box_cxcywh_to_xyxy(pred_boxes).view(-1, 4)  # (B,N,4) --> (BN,4) (x1,y1,x2,y2)
        gt_boxes_vec = box_xywh_to_xyxy(gt_bbox)[:, None, :].repeat((1, num_queries, 1)).view(-1, 4).clamp(min=0.0,
                                                                                                           max=1.0)  # (B,4) --> (B,1,4) --> (B,N,4)
        # compute giou and iou
        try:
            giou_loss, iou = self.objective['giou'](pred_boxes_vec, gt_boxes_vec)  # (BN,4) (BN,4)
        except:
            giou_loss, iou = torch.tensor(0.0).cuda(), torch.tensor(0.0).cuda()
        # compute l1 loss
        l1_loss = self.objective['l1'](pred_boxes_vec, gt_boxes_vec)  # (BN,4) (BN,4)
        # compute location loss
        if 'score_map' in pred_dict:
            location_loss = self.objective['focal'](pred_dict['score_map'], gt_gaussian_maps)
        else:
            location_loss = torch.tensor(0.0, device=l1_loss.device)
        # weighted sum
        loss = self.loss_weight['giou'] * giou_loss + self.loss_weight['l1'] * l1_loss + self.loss_weight['focal'] * location_loss
        if return_status:
            # status for log
            mean_iou = iou.detach().mean()
            status = {"Loss/total": loss.item(),
                      "Loss/giou": giou_loss.item(),
                      "Loss/l1": l1_loss.item(),
                      "Loss/location": location_loss.item(),
                      "IoU": mean_iou.item()}
            return loss, status
        else:
            return loss
