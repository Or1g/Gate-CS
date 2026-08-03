import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
from mpl_toolkits.axes_grid1.inset_locator import zoomed_inset_axes, mark_inset
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import os
import random
from scipy.stats import gaussian_kde
from matplotlib.patches import ConnectionPatch, Rectangle # 确保引入这些

# --- 全局学术样式设置 ---
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'legend.fontsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'mathtext.fontset': 'stix',
})


class UnifiedAcademicVisualizer:
    def __init__(self, image_path, save_dir="paper_figures_final"):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        # 加载并预处理图像
        if os.path.exists(image_path):
            self.img_pil = Image.open(image_path).convert('RGB').resize((224, 224), Image.BICUBIC)
        else:
            print(f"Warning: Image {image_path} not found. Using random noise.")
            self.img_pil = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))

        self.img_np = np.array(self.img_pil)

    def _get_aug_pipeline_result(self):
        """模拟一个组合增强结果"""
        img = self.img_pil.copy()
        if random.random() > 0.5: img = img.transpose(Image.FLIP_LEFT_RIGHT)
        img = img.rotate(random.uniform(-15, 15), resample=Image.BICUBIC)
        w, h = img.size
        img = img.crop((10, 10, w - 10, h - 10)).resize((224, 224))
        img = ImageEnhance.Color(img).enhance(1.2)
        return img

    def _get_residual(self, img1, img2):
        """计算差分热力图数据"""
        arr1, arr2 = np.array(img1).astype(float), np.array(img2).astype(float)
        diff = np.abs(arr1 - arr2)
        return np.mean(diff, axis=2)

    # =========================================================================
    # 图表 1: 增强方法总览与差分分析
    # =========================================================================
    def plot_methods_with_residuals(self):
        augmentations = [
            ("Original", lambda x: x),
            ("Gaussian Blur\n($\sigma=2.0$)", lambda x: x.filter(ImageFilter.GaussianBlur(2))),
            ("Color Jitter\n(Sat=1.5)", lambda x: ImageEnhance.Color(x).enhance(1.5)),
            ("Random Noise\n(Gaussian)", lambda x: Image.fromarray(
                np.clip(np.array(x) + np.random.normal(0, 15, np.array(x).shape), 0, 255).astype(np.uint8))),
        ]

        fig = plt.figure(figsize=(12, 6))
        gs = gridspec.GridSpec(2, 4, height_ratios=[1, 1], wspace=0.1, hspace=0.3)

        for idx, (name, func) in enumerate(augmentations):
            aug_img = func(self.img_pil)

            # 上面一行：显示图像
            ax_img = fig.add_subplot(gs[0, idx])
            ax_img.imshow(aug_img)
            if idx == 0:
                ax_img.set_ylabel("Augmented\nImages", fontsize=11, fontweight='bold')
            ax_img.set_title(name, fontsize=10)
            ax_img.set_xticks([])
            ax_img.set_yticks([])

            # 下面一行：显示差分热力图
            ax_res = fig.add_subplot(gs[1, idx])

            if name == "Original":
                ax_res.hist(np.array(aug_img).ravel(), bins=50, color='gray', alpha=0.7)
                ax_res.set_title("Pixel Dist.", fontsize=9)
                ax_res.set_yticks([])
                ax_res.set_xlim(0, 255)
            else:
                residual = self._get_residual(self.img_pil, aug_img)
                im = ax_res.imshow(residual, cmap='inferno', vmin=0, vmax=50)
                ax_res.set_title(r"$|I_{orig} - I_{aug}|$", fontsize=10)
                ax_res.set_xticks([])
                ax_res.set_yticks([])

                if idx == 3:
                    cbar_ax = fig.add_axes([0.91, 0.15, 0.01, 0.3])
                    fig.colorbar(im, cax=cbar_ax, label='Difference Intensity')

            if idx == 0:
                ax_res.set_ylabel("Residual / Stats", fontsize=11, fontweight='bold')

        plt.suptitle("Figure 1: Visual and Residual Analysis of Augmentation Techniques", y=0.98, fontsize=13,
                     fontweight='bold')

        # 修正：移除 tight_layout，依赖 savefig 的 bbox_inches
        save_path = os.path.join(self.save_dir, 'fig1_methods_residuals.png')
        plt.savefig(save_path, bbox_inches='tight')
        print(f"[Saved] {save_path}")
        plt.close()

    # =========================================================================
    # 图表 2: 统计分布与局部细节
    # =========================================================================
    def plot_distribution_and_zoom(self):
        # 1. 调整画布大小：变得更宽，以容纳并列的放大图
        fig = plt.figure(figsize=(16, 7))

        # 2. 定义网格：2行3列
        # 列0: KDE曲线 (跨两行)
        # 列1: 主图 (原图/增强图)
        # 列2: 放大细节图
        gs = gridspec.GridSpec(2, 3, width_ratios=[1.2, 1, 0.6], wspace=0.15, hspace=0.15)

        # --- 左侧部分：KDE 曲线 (占据左侧整列) ---
        ax_kde = fig.add_subplot(gs[:, 0])
        aug_img = self._get_aug_pipeline_result()
        data_orig = np.array(self.img_pil).flatten()[::10]
        data_aug = np.array(aug_img).flatten()[::10]
        kde_orig = gaussian_kde(data_orig)
        kde_aug = gaussian_kde(data_aug)
        x_range = np.linspace(0, 255, 200)
        ax_kde.plot(x_range, kde_orig(x_range), 'k-', lw=2, label='Original')
        ax_kde.fill_between(x_range, kde_orig(x_range), color='gray', alpha=0.2)
        ax_kde.plot(x_range, kde_aug(x_range), 'r--', lw=2, label='Augmented')
        ax_kde.fill_between(x_range, kde_aug(x_range), color='red', alpha=0.1)
        ax_kde.set_xlabel("Pixel Intensity")
        ax_kde.set_ylabel("Density")
        ax_kde.set_title("(a) Global Distribution Shift", fontsize=12, fontweight='bold')
        ax_kde.legend(loc='upper right')
        ax_kde.grid(True, linestyle=':', alpha=0.5)

        # --- 准备放大区域坐标 (ROI) ---
        h, w, _ = self.img_np.shape
        # 这里定义放大区域的大小和位置 (中心区域)
        roi_w, roi_h = 50, 50
        x1 = w // 2 - roi_w // 2
        y1 = h // 2 - roi_h // 2

        # 准备数据
        noisy_img_pil = self.img_pil.filter(ImageFilter.UnsharpMask(radius=2, percent=150))
        noisy_img = np.array(noisy_img_pil)

        # --- 辅助函数：绘制 "主图 + 独立放大图" 的组合 ---
        def plot_row(row_idx, img_data, title, color, box_label):
            # 1. 绘制主图 (中间列)
            ax_main = fig.add_subplot(gs[row_idx, 1])
            ax_main.imshow(img_data)
            ax_main.set_title(title, fontsize=10, fontweight='bold', loc='left')
            ax_main.axis('off')

            # 在主图上画框 (ROI Box)
            rect = Rectangle((x1, y1), roi_w, roi_h, linewidth=1.5, edgecolor=color, facecolor='none')
            ax_main.add_patch(rect)

            # 2. 绘制放大图 (右侧列)
            ax_zoom = fig.add_subplot(gs[row_idx, 2])
            ax_zoom.imshow(img_data)
            # 设置显示范围来实现放大
            ax_zoom.set_xlim(x1, x1 + roi_w)
            ax_zoom.set_ylim(y1 + roi_h, y1)  # 注意 y 轴翻转适配图像坐标
            ax_zoom.axis('off')

            # 给放大图加个边框，颜色对应
            zoom_border = Rectangle((0, 0), 1, 1, transform=ax_zoom.transAxes,
                                    linewidth=3, edgecolor=color, facecolor='none')
            ax_zoom.add_patch(zoom_border)

            # 3. 绘制连接线 (从主图框 -> 放大图)
            # 连线 A: 主图框右上角 -> 放大图左上角
            con1 = ConnectionPatch(xyA=(0, 1), xyB=(x1 + roi_w, y1),
                                   coordsA="axes fraction", coordsB="data",
                                   axesA=ax_zoom, axesB=ax_main, color=color, alpha=0.4, lw=1)
            # 连线 B: 主图框右下角 -> 放大图左下角
            con2 = ConnectionPatch(xyA=(0, 0), xyB=(x1 + roi_w, y1 + roi_h),
                                   coordsA="axes fraction", coordsB="data",
                                   axesA=ax_zoom, axesB=ax_main, color=color, alpha=0.4, lw=1)
            fig.add_artist(con1)
            fig.add_artist(con2)

            # 添加标签
            ax_zoom.text(1.05, 0.5, box_label, transform=ax_zoom.transAxes,
                         rotation=270, va='center', ha='left', fontsize=9, color=color, fontweight='bold')

        # --- 绘制两行 ---
        # 第一行：原始图像 (黄色框)
        plot_row(0, self.img_np, "Original Image", "#FFD700", "Details")

        # 第二行：增强图像 (红色框)
        plot_row(1, noisy_img, "Augmented Image (Noise/Blur)", "#FF4500", "Artifacts")

        # 添加总标题给右侧区域
        fig.text(0.65, 0.92, "(b) Local Texture Detail Analysis", ha='center', fontsize=12, fontweight='bold')

        save_path = os.path.join(self.save_dir, 'fig2_stats_zoom.png')
        plt.savefig(save_path, bbox_inches='tight')
        print(f"[Saved] {save_path}")
        plt.close()
    # =========================================================================
    # 图表 3: 参数敏感性分析
    # =========================================================================
    def plot_parameter_sensitivity(self):
        params = {
            'Rotation (deg)': [0, 15, 30, 45, 60],
            'Gaussian Blur ($\sigma$)': [0.0, 1.0, 2.0, 3.0, 4.0],
            'Brightness Factor': [1.0, 0.7, 0.4, 1.3, 1.6]
        }

        fig = plt.figure(figsize=(10, 7))
        gs = gridspec.GridSpec(3, 6, width_ratios=[0.2, 1, 1, 1, 1, 1], wspace=0.05, hspace=0.1)

        row = 0
        for method_name, values in params.items():
            ax_label = fig.add_subplot(gs[row, 0])
            ax_label.text(0.5, 0.5, method_name, rotation=90, va='center', ha='center', fontweight='bold', fontsize=10)
            ax_label.axis('off')

            for col, val in enumerate(values):
                ax = fig.add_subplot(gs[row, col + 1])

                img_t = self.img_pil.copy()
                if 'Rotation' in method_name:
                    img_t = img_t.rotate(val, expand=False, resample=Image.BICUBIC)
                elif 'Blur' in method_name:
                    img_t = img_t.filter(ImageFilter.GaussianBlur(val))
                elif 'Brightness' in method_name:
                    img_t = ImageEnhance.Brightness(img_t).enhance(val)

                ax.imshow(img_t)
                if row == 0:
                    ax.set_title(f"Val={val}", fontsize=9)

                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_linewidth(0.5)
            row += 1

        plt.suptitle("Figure 3: Parameter Sensitivity Analysis", y=0.96, fontsize=13, fontweight='bold')
        save_path = os.path.join(self.save_dir, 'fig3_sensitivity.png')
        plt.savefig(save_path, bbox_inches='tight')
        print(f"[Saved] {save_path}")
        plt.close()

    # =========================================================================
    # 图表 4: 流程与性能影响
    # =========================================================================
    def plot_pipeline_and_impact(self):
        fig = plt.figure(figsize=(12, 9))
        gs = gridspec.GridSpec(2, 1, height_ratios=[1, 1.2], hspace=0.3)

        # --- 流程图 ---
        ax_flow = fig.add_subplot(gs[0])
        ax_flow.set_xlim(0, 10)
        ax_flow.set_ylim(0, 4)
        ax_flow.axis('off')
        ax_flow.set_title("(a) Data Augmentation Pipeline", fontsize=12, loc='left')

        steps = [
            (1, 2, "Original\nInput"),
            (3, 2, "Geometric\n(Flip/Rotate)"),
            (5, 2, "Photometric\n(Color/Bri)"),
            (7, 2, "Texture\n(Blur/Noise)"),
            (9, 2, "Model\nInput")
        ]

        for i, (x, y, label) in enumerate(steps):
            circle = patches.FancyBboxPatch((x - 0.8, y - 0.4), 1.6, 0.8, boxstyle="round,pad=0.1",
                                            fc='#E8F4F8', ec='#2E86AB', lw=2)
            ax_flow.add_patch(circle)
            ax_flow.text(x, y, label, ha='center', va='center', fontsize=9, fontweight='bold')

            if i < len(steps) - 1:
                next_x = steps[i + 1][0]
                ax_flow.annotate("", xy=(next_x - 0.9, y), xytext=(x + 0.9, y),
                                 arrowprops=dict(arrowstyle="->", lw=2, color="#555555"))
                ax_flow.text((x + next_x) / 2, y + 0.2, "p=0.5", ha='center', fontsize=8, style='italic')

        # --- 性能对比 ---
        ax_perf = fig.add_subplot(gs[1])
        metrics = ['MAE (↓)', 'RMSE (↓)', 'R² Score (↑)']
        baseline = [15.42, 21.85, 0.76]
        method_a = [13.20, 18.90, 0.82]
        method_b = [11.50, 16.45, 0.88]

        x = np.arange(len(metrics))
        width = 0.25
        c1, c2, c3 = '#D3D3D3', '#87CEEB', '#4682B4'

        rects1 = ax_perf.bar(x - width, baseline, width, label='Baseline (No Aug)', color=c1, edgecolor='black',
                             alpha=0.8)
        rects2 = ax_perf.bar(x, method_a, width, label='Geometric Only', color=c2, edgecolor='black', alpha=0.9)
        rects3 = ax_perf.bar(x + width, method_b, width, label='Full Pipeline (Ours)', color=c3, edgecolor='black',
                             alpha=1.0)

        ax_perf.set_ylabel('Metric Value')
        ax_perf.set_title('(b) Model Performance Comparison (Ablation Study)', fontsize=12, loc='left')
        ax_perf.set_xticks(x)
        ax_perf.set_xticklabels(metrics)
        ax_perf.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False)
        ax_perf.grid(True, axis='y', linestyle='--', alpha=0.4)

        def autolabel(rects):
            for rect in rects:
                height = rect.get_height()
                ax_perf.annotate(f'{height:.2f}',
                                 xy=(rect.get_x() + rect.get_width() / 2, height),
                                 xytext=(0, 3),
                                 textcoords="offset points",
                                 ha='center', va='bottom', fontsize=8)

        autolabel(rects1)
        autolabel(rects2)
        autolabel(rects3)

        # 修正：移除 tight_layout，消除警告
        save_path = os.path.join(self.save_dir, 'fig4_pipeline_impact.png')
        plt.savefig(save_path, bbox_inches='tight')
        print(f"[Saved] {save_path}")
        plt.close()


if __name__ == "__main__":
    # 配置：修改为你的实际路径
    # 注意：使用 r'' 原始字符串，避免 Windows 路径转义问题
    IMG_DIR = r"F:\PM2.5_monitor\code\AQICNNLSTM-main\dataall\test"  # 确保这是文件夹路径

    # 自动寻找图片
    image_path = None
    if os.path.exists(IMG_DIR):
        for f in os.listdir(IMG_DIR):
            if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp')):
                image_path = os.path.join(IMG_DIR, f)
                print(f"Using image: {image_path}")
                break

    if image_path is None:
        print(f"❌ Error: No images found in {IMG_DIR}")
        exit()

    viz = UnifiedAcademicVisualizer(image_path)

    print("Generating Academic Figures (Warning Free Version)...")
    viz.plot_methods_with_residuals()
    viz.plot_distribution_and_zoom()
    viz.plot_parameter_sensitivity()
    viz.plot_pipeline_and_impact()

    print("\nDone! Figures are saved in 'paper_figures_final'.")