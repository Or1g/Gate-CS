import os
import numpy as np
import matplotlib.pyplot as plt
import torch
from tqdm import tqdm


class LRPAnalyzer:
    """
    LRP 归因分析器
    用于计算模型梯度归因，保存像素级相关性数据(.npz)，并生成高质量可视化图表。
    """

    # CLIP 预处理的标准均值和方差 (用于反归一化图片)
    CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073])
    CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711])

    def __init__(self, model, device, output_root):
        """
        初始化分析器
        :param model: 已加载权重的模型 (必须包含 get_lrp_attribution 方法)
        :param device: torch.device
        :param output_root: 结果保存根目录
        """
        self.model = model
        self.device = device
        self.output_root = output_root

        # 创建子目录
        self.npz_dir = os.path.join(output_root, "lrp_pixel_data")
        self.viz_dir = os.path.join(output_root, "lrp_visualizations")
        os.makedirs(self.npz_dir, exist_ok=True)
        os.makedirs(self.viz_dir, exist_ok=True)

    @staticmethod
    def visualize_lrp_high_quality(
            original_img: np.ndarray,
            attribution: np.ndarray,
            task_name: str,
            save_path: str = None,
            dpi: int = 300,
            show_colorbar: bool = True,
            enhance_contrast: bool = True,
            alpha: float = 0.55,
            cmap: str = "seismic",
            figsize=(15, 5),
    ):
        """
        生成并保存高质量的 LRP 归因图 (原图 | 热力图 | 叠加图)
        """
        # 如果归因图是 (C, H, W)，在通道维度求和
        if attribution.ndim == 3:
            attr_map = attribution.sum(axis=0)
        else:
            attr_map = attribution

        # 1. 基础归一化 (保留正负符号，用于 seismic 等双色 cmap)
        abs_max = np.abs(attr_map).max()
        attr_norm = attr_map / (abs_max + 1e-9)

        # 2. 对比度增强 (截断极值)
        if enhance_contrast:
            p_low, p_high = np.percentile(attr_map, [1, 99])
            attr_clip = np.clip(attr_map, p_low, p_high)
            abs_max_clip = np.abs(attr_clip).max()
            attr_norm = attr_clip / (abs_max_clip + 1e-9)

        # 3. 确保原图是 uint8 格式
        if original_img.dtype != np.uint8:
            # 假设输入是 [0, 1] 的 float
            original_img = (original_img * 255).astype(np.uint8)

        # 4. 绘图
        fig, axes = plt.subplots(1, 3, figsize=figsize, constrained_layout=True)

        # 子图1: 原图
        axes[0].imshow(original_img)
        axes[0].set_title("Original Image", fontsize=12)
        axes[0].axis("off")

        # 子图2: 纯热力图
        im = axes[1].imshow(attr_norm, cmap=cmap, vmin=-1, vmax=1)
        axes[1].set_title(f"{task_name.upper()} LRP Attribution", fontsize=12)
        axes[1].axis("off")
        if show_colorbar:
            cbar = plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
            cbar.set_ticks([-1, -0.5, 0, 0.5, 1])
            cbar.set_label("Normalized Relevance", rotation=270, labelpad=15)

        # 子图3: 叠加图
        axes[2].imshow(original_img)
        axes[2].imshow(attr_norm, cmap=cmap, vmin=-1, vmax=1, alpha=alpha)
        axes[2].set_title("Overlay", fontsize=12)
        axes[2].axis("off")

        if save_path:
            plt.savefig(save_path, dpi=dpi, bbox_inches="tight", pad_inches=0)

        plt.close(fig)

    def run_analysis(self, dataloader, tasks=["aqi", "pm2", "pm10"], method="integrated_grad", viz_interval=96):
        """
        执行全量分析：保存 .npz 数据并按间隔生成可视化图
        :param dataloader: 数据加载器
        :param tasks: 需要分析的任务列表
        :param method: 归因方法 (integrated_grad, gradient 等，取决于模型实现)
        :param viz_interval: 每隔多少张图片生成一次可视化图
        """
        self.model.eval()
        count = 0

        print(f"[LRP] 开始分析，结果将保存至: {self.output_root}")
        print(f"[LRP] 正在保存 .npz (所有样本) 和 .png (每 {viz_interval} 张样本)...")

        for x, _ in tqdm(dataloader, desc="Computing LRP"):
            x = x.to(self.device)
            B, C, H, W = x.shape

            # 1. 计算所有任务的归因
            # contrib shape: (Batch, Num_Tasks, H, W)
            batch_contribs = []

            for t in tasks:
                # 假设模型实现了 get_lrp_attribution 接口
                # 返回形状通常为 (B, C, H, W) 或 (B, H, W)
                attr = self.model.get_lrp_attribution(x, task=t, method=method)

                # 如果返回包含通道维度，则在通道维求和压缩
                if attr.dim() == 4:
                    attr = attr.sum(dim=1)

                batch_contribs.append(attr.detach().cpu().numpy())

            # 堆叠任务维度 -> (B, 3, H, W)
            batch_contribs = np.stack(batch_contribs, axis=1)

            # 2. 逐样本保存与可视化
            for b in range(B):
                base_name = f"img_{count:06d}"

                # A. 保存原始像素级贡献值 (.npz)
                # 动态生成参数字典，例如 aqi=..., pm2=...
                save_dict = {task: batch_contribs[b, i] for i, task in enumerate(tasks)}
                np.savez_compressed(
                    os.path.join(self.npz_dir, base_name + ".npz"),
                    **save_dict
                )

                # B. 可视化 (按间隔采样)
                if count % viz_interval == 0:
                    # 反归一化图片以便显示
                    img_np = x[b].cpu().permute(1, 2, 0).numpy()
                    img_np = (img_np * self.CLIP_STD + self.CLIP_MEAN).clip(0, 1)

                    for idx, tname in enumerate(tasks):
                        save_path = os.path.join(self.viz_dir, f"{base_name}_{tname}.png")

                        self.visualize_lrp_high_quality(
                            original_img=img_np,
                            attribution=batch_contribs[b, idx],
                            task_name=tname,
                            save_path=save_path,
                            dpi=300,
                            enhance_contrast=True
                        )

                count += 1

        print(f"[LRP] 分析完成。共处理 {count} 张图像。")
        print(f"      数据路径: {self.npz_dir}")
        print(f"      可视化路径: {self.viz_dir}")