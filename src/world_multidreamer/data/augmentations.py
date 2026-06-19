from __future__ import annotations

import math
import warnings

import albumentations as A
import cv2
import numpy as np
import torch


def resize_preserve_aspect_area_then_crop(
    h: int,
    w: int,
    max_area: int | None = 256**2,
    m: int = 32,
) -> tuple[tuple[int, int], tuple[int, int]]:
    area_scale = 1.0 if max_area is None else min(1.0, math.sqrt(max_area / (h * w)))
    short_side, long_side = (h, w) if h <= w else (w, h)
    resized_short = max(m, int((short_side * area_scale) // m) * m)
    resized_long = int(long_side * (resized_short / short_side))
    resized = (resized_short, resized_long) if h <= w else (resized_long, resized_short)
    cropped = (resized[0] - resized[0] % m, resized[1] - resized[1] % m)
    return resized, cropped


def apply_with_replay(transform, images, replay=None):
    tensors = []
    current_replay = replay
    can_replay = hasattr(transform, "replay")
    for image in images:
        array = np.asarray(image)
        if can_replay and current_replay is not None:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                result = transform.replay(image=array, saved_augmentations=current_replay)
        else:
            result = transform(image=array)
            if can_replay:
                current_replay = result["replay"]
        out = result["image"]
        if out.dtype == np.float32:
            out = (out * 255).astype(np.uint8)
        if out.dtype != np.uint8:
            raise ValueError(f"Expected uint8 image after augmentation, got {out.dtype}")
        tensors.append(torch.from_numpy(out).permute(2, 0, 1))
    return tensors, current_replay


class AspectAreaResizeAndCrop(A.DualTransform):
    _logged_shapes: set[tuple[int, int]] = set()

    def __init__(
        self,
        max_area: int = 65536,
        m: int = 32,
        interpolation: int = cv2.INTER_AREA,
        p: float = 1.0,
        always_apply: bool | None = None,
    ):
        super().__init__(p=p, always_apply=always_apply)
        self.max_area = max_area
        self.m = m
        self.interpolation = interpolation

    def apply(self, img, resize_hw=(0, 0), crop_coords=(0, 0, 0, 0), **params):
        h_r, w_r = resize_hw
        x_min, y_min, x_max, y_max = crop_coords
        resized = cv2.resize(img, (w_r, h_r), interpolation=self.interpolation)
        return resized[y_min:y_max, x_min:x_max]

    def get_params_dependent_on_data(self, params, data):
        h, w = params["shape"][:2]
        (h_r, w_r), (h_c, w_c) = resize_preserve_aspect_area_then_crop(
            h,
            w,
            max_area=self.max_area,
            m=self.m,
        )
        if (h, w) not in self._logged_shapes:
            self._logged_shapes.add((h, w))
            print(f"[AspectAreaResizeAndCrop] ({h}, {w}) -> ({h_r}, {w_r}) -> ({h_c}, {w_c})")
        y_min = (h_r - h_c) // 2
        x_min = (w_r - w_c) // 2
        return {
            "resize_hw": (h_r, w_r),
            "crop_coords": (x_min, y_min, x_min + w_c, y_min + h_c),
        }

    def get_transform_init_args_names(self):
        return ("max_area", "m", "interpolation")


class _FractionalCropAndResizeBase(A.DualTransform):
    def __init__(
        self,
        crop_fraction: float = 0.95,
        interpolation: int = cv2.INTER_LINEAR,
        p: float = 1.0,
        always_apply: bool | None = None,
    ):
        super().__init__(p=p, always_apply=always_apply)
        if not 0.0 < crop_fraction <= 1.0:
            raise ValueError("crop_fraction must be in (0.0, 1.0]")
        self.crop_fraction = crop_fraction
        self.interpolation = interpolation

    def apply(
        self,
        img: np.ndarray,
        crop_coords: tuple[int, int, int, int] = (0, 0, 0, 0),
        out_hw: tuple[int, int] = (0, 0),
        **params,
    ) -> np.ndarray:
        x_min, y_min, x_max, y_max = crop_coords
        h_out, w_out = out_hw
        return cv2.resize(
            img[y_min:y_max, x_min:x_max],
            (w_out, h_out),
            interpolation=self.interpolation,
        )

    def _origin(self, max_y: int, max_x: int) -> tuple[int, int]:
        raise NotImplementedError

    def get_params_dependent_on_data(self, params, data):
        h, w = params["shape"][:2]
        crop_h = max(1, int(h * self.crop_fraction))
        crop_w = max(1, int(w * self.crop_fraction))
        y_min, x_min = self._origin(h - crop_h, w - crop_w)
        return {
            "crop_coords": (x_min, y_min, x_min + crop_w, y_min + crop_h),
            "out_hw": (h, w),
        }

    def get_transform_init_args_names(self) -> tuple[str, ...]:
        return ("crop_fraction", "interpolation")


class FractionalRandomCropAndResize(_FractionalCropAndResizeBase):
    def _origin(self, max_y: int, max_x: int) -> tuple[int, int]:
        y = np.random.randint(0, max_y + 1) if max_y > 0 else 0
        x = np.random.randint(0, max_x + 1) if max_x > 0 else 0
        return y, x


class FractionalCenterCropAndResize(_FractionalCropAndResizeBase):
    def _origin(self, max_y: int, max_x: int) -> tuple[int, int]:
        return max_y // 2, max_x // 2


def build_image_transformations_albumentations(
    image_max_area: int = 65536,
    image_resize_m: int = 32,
    random_crop_fraction: float | None = None,
    random_rotation_angle: int | None = None,
    color_jitter_params: dict | None = None,
) -> tuple[A.BaseCompose, A.BaseCompose]:
    train_steps = [_resize_step(image_max_area, image_resize_m)]
    eval_steps = [_resize_step(image_max_area, image_resize_m)]

    if random_crop_fraction is not None:
        if not 0.0 < random_crop_fraction <= 1.0:
            raise ValueError(f"random_crop_fraction must be in (0.0, 1.0], got {random_crop_fraction}")
        train_steps.append(FractionalRandomCropAndResize(random_crop_fraction))
        eval_steps.append(FractionalCenterCropAndResize(random_crop_fraction))

    if random_rotation_angle:
        train_steps.append(A.Rotate(limit=random_rotation_angle, p=1.0))

    if color_jitter_params is not None:
        train_steps.append(
            A.ColorJitter(
                brightness=color_jitter_params.get("brightness", 0.0),
                contrast=color_jitter_params.get("contrast", 0.0),
                saturation=color_jitter_params.get("saturation", 0.0),
                hue=color_jitter_params.get("hue", 0.0),
                p=1.0,
            )
        )

    return A.ReplayCompose(train_steps, p=1.0), A.Compose(eval_steps)


def _resize_step(image_max_area: int, image_resize_m: int) -> AspectAreaResizeAndCrop:
    return AspectAreaResizeAndCrop(
        max_area=image_max_area,
        m=image_resize_m,
        interpolation=cv2.INTER_AREA,
    )
