# fusiongenerator.py  (完全覆盖原文件即可)

import sys, os, cv2, math, random
import numpy as np
import keras
from PIL import Image
import torchvision.transforms as T
import torch

# 如果需要 clip.load 只是为了拿 mean/std，可省去
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073])
CLIP_STD  = torch.tensor([0.26862954, 0.26130258, 0.27577711])


def build_transform(aug: bool):
    """根据 aug 标志返回训练或验证增广管线"""
    if aug:
        return T.Compose([
            T.Resize((256, 256)),
            T.RandomHorizontalFlip(0.5),
            T.RandomVerticalFlip(0.3),
            T.RandomRotation(25),
            T.ColorJitter(0.3, 0.3, 0.3, 0.15),
            T.RandomResizedCrop(224, scale=(0.6, 1.0)),
            T.RandomAffine(degrees=15, translate=(0.2, 0.2), shear=15),
            T.GaussianBlur((5, 9), sigma=(0.1, 5)),
            T.RandomPerspective(distortion_scale=0.2, p=0.3),
            T.Resize((224, 224))
        ])
    else:                                       # 验证 / 测试
        return T.Compose([
            T.Resize((224, 224))
        ])


class DataGenerator(keras.utils.Sequence):
    """
    用于多任务回归 (AQI, PM2.5, PM10) 的图像 + 时间向量生成器
    每次返回: (imgs_tensor, time_tensor), [aqi, pm2, pm10]
    """
    def __init__(self,
                 images: np.ndarray,
                 labels=None,               # list(3) or None
                 times=None,                # (N, time_dim) or None
                 batch_size=32,
                 shuffle=True,
                 random_state=42,
                 aug=False):

        self.files  = np.asarray(images)
        self.labels = labels
        self.times  = None if times is None else np.asarray(times)

        assert (self.times is None) or (len(self.times) == len(self.files)), \
               "times 与 images 数量不一致"

        self.batch_size   = batch_size
        self.shuffle      = shuffle
        self.random_state = random_state
        self.aug          = aug

        # 归一化常量
        self.clip_mean = CLIP_MEAN[:, None, None]
        self.clip_std  = CLIP_STD[:, None, None]

        # 增强管线
        self.tf = build_transform(aug)

        self.on_epoch_end()

    # ----------------------------------------------------
    def __len__(self):
        return math.ceil(len(self.files) / self.batch_size)

    def on_epoch_end(self):
        self.indexes = np.arange(len(self.files))
        if self.shuffle:
            rng = np.random.RandomState(self.random_state)
            rng.shuffle(self.indexes)

    # ----------------------------------------------------
    def __getitem__(self, idx):
        batch_idx = self.indexes[idx * self.batch_size:(idx + 1) * self.batch_size]
        return self._build_batch(batch_idx)

    # 让 DataGenerator 可以直接 “for x in gen”
    def __iter__(self):
        for i in range(self.__len__()):
            yield self.__getitem__(i)

    # ----------------------------------------------------
    def _build_batch(self, batch_indexes):
        imgs, keeps = [], []                       # keeps 记录成功读取的索引
        for gidx in batch_indexes:
            img_path = self.files[gidx]
            img = cv2.imread(img_path)
            if img is None:
                print(f"[DataGen] 读图失败: {img_path}")
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(img)
            pil = self.tf(pil)                     # 增强 / Resize

            # 归一化到 [0,1] 之后再做 CLIP 标准化
            tensor = (T.ToTensor())(pil)
            tensor = (tensor - self.clip_mean) / self.clip_std
            imgs.append(tensor.unsqueeze(0))
            keeps.append(gidx)

        if not imgs:                               # 整个 batch 坏掉
            x_dummy = torch.empty(0, 3, 224, 224)
            t_dummy = None if self.times is None else torch.empty(0, self.times.shape[1])
            return (x_dummy, t_dummy), None

        x = torch.cat(imgs, 0)                     # (B,3,224,224)

        # ---- time vector
        if self.times is not None:
            t_np = self.times[keeps]
            t = torch.as_tensor(t_np, dtype=torch.float32)
        else:
            t = None

        # ---- labels
        y_list = None
        if self.labels is not None:
            y_list = []
            for arr in self.labels:                # 三个任务
                y = torch.as_tensor(arr[keeps], dtype=torch.float32)
                y_list.append(y)

        return (x, t), y_list

    # ----------------------------------------------------
    # 新增：随机增强一张图，用于 Samples-Grid 可视化
    # 返回的是 numpy.uint8 的 HWC 图像，方便 matplotlib 直接 imshow
    def random_aug(self, img_path: str):
        """
        img_path -> numpy(H,W,3) after SAME augment pipeline (aug=True)
        如果实例化时 aug=False，也会按 '训练增强' 方式走一遍增强，以便展示。
        """
        pil = Image.open(img_path).convert("RGB")
        pil = build_transform(True)(pil)           # 强制用训练增强
        return np.array(pil)                       # uint8
