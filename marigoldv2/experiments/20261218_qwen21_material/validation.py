"""Validation of the roughness + metallic picture (R = roughness, G = metallic; B is not
scored). Each channel is scored on its own, beside what one flat value per picture would
score, so that a network which answers a grey with no detail shows in the numbers; the
metallic channel also by label, so that one which never answers "metal" shows too."""

import importlib

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from marigoldv2.core.registry import register
from marigoldv2.validation.util import get_nested_key

_albedo = importlib.import_module(
    "marigoldv2.experiments.20260803_qwen_albedo.validation"
)

CHANNELS = ("roughness", "metallic")
METAL = 0.5  # a metallic value above this counts as metal


def _at_mask(pred, gt, mask):
    """One picture's prediction and label at its masked pixels, the scored channels
    only: [N, 2] each."""
    _, valid = _albedo.albedo_errors(pred, gt, mask)
    gt = _albedo._channels(gt).to(valid.device).float()
    pred = _albedo._channels(pred).float()
    if pred.shape[-2:] != gt.shape[-2:]:
        pred = F.interpolate(
            pred, size=gt.shape[-2:], mode="bilinear", align_corners=False
        )
    return tuple(
        picture.permute(0, 2, 3, 1)[valid][:, : len(CHANNELS)] for picture in (pred, gt)
    )


@register("validation_steps")
class ComputeMaterialMetrics:
    """Per picture, over the mask: each channel's MAE and PSNR, and ``material_mae``, the
    mean of the two MAEs (the main metric). Beside each MAE its ``..._flat_mae``: what the
    best single value for that picture would score (the label's mean distance from its
    median): how much of a low MAE the labels' own flatness gives away. It is picked with
    the label in hand, so a network may stay above it and still tell the materials apart.

    Over all masked pixels of the set (pixel weighted): the metallic MAE where the label
    is metal (``metallic_mae_metal``) and where it is not (``metallic_mae_nonmetal``),
    how often metal is told from non-metal (``metal_accuracy``) and how much of the set
    is metal (``metal_share``: answering "never metal" is right 1 - metal_share of the
    time)."""

    def __init__(
        self,
        pred_key="out/material_pred",
        gt_key="material_gt",
        mask_key="valid_mask",
        **_,
    ):
        self.pred_key = str(pred_key)
        self.gt_key = str(gt_key)
        self.mask_key = str(mask_key)

    def __call__(self, batch):
        pred = get_nested_key(batch, self.pred_key)
        gt = get_nested_key(batch, self.gt_key)
        mask = get_nested_key(batch, self.mask_key)
        if pred is None or gt is None or mask is None:
            raise KeyError("ComputeMaterialMetrics: missing prediction, label or mask")
        tracker = batch["metric_tracker"]
        for index in range(_albedo._batch_size(pred)):
            answer, label = _at_mask(
                *(_albedo._batch_item(value, index) for value in (pred, gt, mask))
            )
            pixels = label.shape[0]
            if pixels == 0:
                continue
            errors = (answer - label).abs()
            mae, mse = errors.mean(dim=0), errors.square().mean(dim=0)
            flat_mae = (label - label.median(dim=0).values).abs().mean(dim=0)
            values = {"material_mae": mae.mean(), "material_flat_mae": flat_mae.mean()}
            for channel, name in enumerate(CHANNELS):
                values[f"{name}_mae"] = mae[channel]
                values[f"{name}_flat_mae"] = flat_mae[channel]
                values[f"{name}_psnr"] = -10.0 * torch.log10(
                    mse[channel].clamp_min(1.0e-12)
                )
            for name, value in values.items():
                tracker.update(name, float(value))

            metal = label[:, 1] > METAL
            told = (answer[:, 1] > METAL) == metal
            tracker.update("metal_accuracy", float(told.float().mean()), n=pixels)
            tracker.update("metal_share", float(metal.float().mean()), n=pixels)
            for name, where in (
                ("metallic_mae_metal", metal),
                ("metallic_mae_nonmetal", ~metal),
            ):
                count = int(where.sum())
                if count:
                    tracker.update(name, float(errors[where, 1].mean()), n=count)
        return batch


@register("validation_steps")
class VisualizeMaterialComparison:
    """Two rows per picture: the input, then the roughness label, prediction and error;
    the loss mask, then the metallic label, prediction and error."""

    def __init__(
        self,
        rgb_key="rgb_norm",
        pred_key="out/material_pred",
        gt_key="material_gt",
        mask_key="valid_mask",
        folder_name="material_comparison",
        file_path_key="rgb_path",
        max_error=1.0,
        **_,
    ):
        self.rgb_key = str(rgb_key)
        self.pred_key = str(pred_key)
        self.gt_key = str(gt_key)
        self.mask_key = str(mask_key)
        self.folder_name = str(folder_name)
        self.file_path_key = str(file_path_key)
        self.max_error = float(max_error)

    def __call__(self, batch):
        rgb, pred, gt, mask = (
            get_nested_key(batch, key)
            for key in (self.rgb_key, self.pred_key, self.gt_key, self.mask_key)
        )
        output_dir = _albedo._output_dir(batch, self.folder_name)
        panel = _albedo._title_panel
        for index in range(_albedo._batch_size(pred)):
            rgb_i, pred_i, gt_i, mask_i = (
                _albedo._batch_item(value, index) for value in (rgb, pred, gt, mask)
            )
            rows = [
                [panel(_albedo._rgb_image(rgb_i), "Input RGB")],
                [panel(_albedo._gray_rgb(mask_i.float()), "Loss mask")],
            ]
            for channel, row in enumerate(rows):
                name = CHANNELS[channel].capitalize()
                one = slice(channel, channel + 1)
                error = _albedo._error_rgb(
                    pred_i[one], gt_i[one], mask_i, self.max_error
                )
                row += [
                    panel(_albedo._gray_rgb(gt_i[channel], mask_i), f"{name} label"),
                    panel(
                        _albedo._gray_rgb(pred_i[channel], mask_i),
                        f"{name} prediction",
                    ),
                    panel(error, f"{name} error (0-{self.max_error:g})"),
                ]
            image = np.concatenate([np.concatenate(row, axis=1) for row in rows])
            name = _albedo._base_name(batch, index, self.file_path_key)
            path = output_dir / f"{name}.png"
            cv2.imwrite(str(path), image)
            _albedo._record(batch, self.folder_name, path, index)
        return batch
