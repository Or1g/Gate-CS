# import os
# import sys
# import numpy as np
# import matplotlib.pyplot as plt
# import os
#
# # 1. Set environment variables to resolve library conflicts
# os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
# os.environ['OMP_NUM_THREADS'] = '1'
# os.environ['FOR_DISABLE_CONSOLE_CTRL_HANDLER'] = 'TRUE'  # Disable Fortran Ctrl-C handling
#
# # 2. Import and set matplotlib early to avoid GUI conflicts
# import matplotlib
#
# matplotlib.use('Agg')  # Use non-interactive backend
# import matplotlib.pyplot as plt
#
# # 4. Global Font Configuration
# matplotlib.rcParams['font.family'] = 'sans-serif'
# matplotlib.rcParams['font.sans-serif'] = ['Arial', 'Liberation Sans', 'DejaVu Sans'] # 优先使用Arial
# matplotlib.rcParams['font.size'] = 18          # 设置全局基础字体为18号
# matplotlib.rcParams['axes.titlesize'] = 18     # 轴标题
# matplotlib.rcParams['axes.labelsize'] = 18     # 轴标签
# matplotlib.rcParams['xtick.labelsize'] = 18    # X轴刻度
# matplotlib.rcParams['ytick.labelsize'] = 18    # Y轴刻度
# matplotlib.rcParams['legend.fontsize'] = 18    # 图例
# # 增强学术感设置
# matplotlib.rcParams['axes.linewidth'] = 1.5      # 边框加粗
# matplotlib.rcParams['xtick.major.width'] = 1.5    # 刻度线加粗
# matplotlib.rcParams['ytick.major.width'] = 1.5
# matplotlib.rcParams['axes.grid'] = True           # 开启网格
# matplotlib.rcParams['grid.linestyle'] = '--'      # 虚线网格
# matplotlib.rcParams['grid.alpha'] = 0.5           # 网格透明度
# matplotlib.rcParams['figure.autolayout'] = True   # 自动调整间距
#
# # 定义学术配色
# COLOR_PRIMARY = '#4E79A7'  # 经典的学术蓝
# COLOR_SECONDARY = '#E15759' # 醒目的学术红
# COLOR_ACCENT = '#59A14F'    # 稳重的学术绿
#
# # 3. Suppress warnings
# import warnings
#
# warnings.filterwarnings('ignore')
#
# print("=" * 80)
# print("Histogram Smoothing Visualization Tool - Simplified Version")
# print("=" * 80)
#
#
# def load_data_safely(excel_path):
#     """Load data safely"""
#     try:
#         import pandas as pd
#         print(f"Loading data: {excel_path}")
#
#         # Try different reading engines
#         try:
#             df = pd.read_excel(excel_path, engine='openpyxl')
#         except:
#             try:
#                 df = pd.read_excel(excel_path, engine='xlrd')
#             except:
#                 df = pd.read_excel(excel_path)
#
#         print(f"✓ Data loaded successfully")
#         print(f"  Data shape: {df.shape}")
#         print(f"  Available columns: {[col for col in df.columns if col in ['AQI', 'PM2.5', 'PM10', 'Time', 'Image Name']]}")
#
#         return df
#     except Exception as e:
#         print(f"✗ Data load failed: {e}")
#         return None
#
#
# def basic_histogram_smoothing_visualization(data, target_column, save_dir):
#     """
#     Basic version of histogram smoothing visualization
#     Avoids complex scientific computing library dependencies where possible
#     """
#     import numpy as np
#
#     if target_column not in data.columns:
#         print(f"  ✗ Column '{target_column}' does not exist")
#         return
#
#     # Extract data
#     values = data[target_column].dropna().values.astype(float)
#
#     if len(values) == 0:
#         print(f"  ✗ No valid data")
#         return
#
#     print(f"\nProcessing {target_column}:")
#     print(f"  Samples: {len(values):,}")
#     print(f"  Range: [{values.min():.2f}, {values.max():.2f}]")
#     print(f"  Mean: {values.mean():.2f}, Std Dev: {values.std():.2f}")
#
#     # Create save directory
#     os.makedirs(save_dir, exist_ok=True)
#
#     # ============ Step 1: Raw Data Distribution ============
#     plt.figure(figsize=(12, 8))
#
#     # Subplot 1: Raw Histogram
#     plt.subplot(2, 3, 1)
#     n, bins, patches = plt.hist(values, bins=50, color='lightblue',
#                                 edgecolor='black', alpha=0.7)
#     plt.xlabel(f'{target_column} Value')
#     plt.ylabel('Count')
#     plt.title(f'1. {target_column} Raw Distribution')
#     plt.grid(True, alpha=0.3)
#
#     stats_text = f'Total: {len(values):,}\nMean: {values.mean():.1f}\nStd: {values.std():.1f}'
#     plt.text(0.05, 0.95, stats_text, transform=plt.gca().transAxes,
#              fontsize=9, verticalalignment='top',
#              bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
#
#     plt.xlim(0, 300)  # 【修改】统一刻度
#
#     # ============ Step 2: Fine Binning ============
#     plt.subplot(2, 3, 2)
#
#     # Manual histogram implementation (avoiding scipy dependency)
#     bin_width = (values.max() - values.min()) / 200  # Use 200 bins
#     fine_bins = np.arange(values.min() - bin_width * 2,
#                           values.max() + bin_width * 2,
#                           bin_width)
#
#     hist_raw, _ = np.histogram(values, bins=fine_bins)
#     bin_centers = (fine_bins[:-1] + fine_bins[1:]) / 2
#
#     plt.bar(bin_centers, hist_raw, width=bin_width * 0.8,
#             color='skyblue', edgecolor='navy', alpha=0.7)
#     plt.xlabel(f'{target_column} Value')
#     plt.ylabel('Bin Count')
#     plt.title(f'2. Fine Binning (Width={bin_width:.4f})')
#     plt.grid(True, alpha=0.3)
#     plt.xlim(0, 300)  # 【修改】统一刻度
#
#     # ============ Step 3: Count Clipping ============
#
#     plt.subplot(2, 3, 3)
#
#     clip_range = (0, 1000)
#     hist_clipped = np.clip(hist_raw, clip_range[0], clip_range[1])
#
#     plt.plot(bin_centers, hist_raw, 'b-', alpha=0.3, linewidth=1, label='Raw Count')
#     plt.plot(bin_centers, hist_clipped, 'r-', alpha=0.7, linewidth=1.5, label='Clipped Count')
#
#     plt.axhline(y=clip_range[1], color='red', linestyle='--', linewidth=1, alpha=0.6, label='Threshold')
#
#
#     # Calculate clipping stats
#     clip_up = np.sum(hist_raw > clip_range[1])
#     clip_low = np.sum(hist_raw < clip_range[0])
#     clip_total = clip_up + clip_low
#
#     plt.xlabel(f'{target_column} Value')
#     plt.ylabel('Count')
#     plt.title(f'3. Count Clipping')
#     plt.legend(fontsize=8, loc='upper right', framealpha=0.5)
#
#     clip_stats = f'Upper Clip: {clip_up}\nLower Clip: {clip_low}'
#     plt.text(0.05, 0.95, clip_stats, transform=plt.gca().transAxes,
#              fontsize=7, verticalalignment='top', horizontalalignment='left',
#              bbox=dict(boxstyle='round', facecolor='white', alpha=0.7, edgecolor='none'))
#
#     plt.grid(True, alpha=0.3)
#
#     # Add clipping statistics text
#     clip_stats = f'Clip Stats:\nUpper Clip: {clip_up}\nLower Clip: {clip_low}\nTotal: {clip_total}'
#     plt.text(0.95, 0.95, clip_stats, transform=plt.gca().transAxes,
#              fontsize=8, verticalalignment='top', horizontalalignment='right',
#              bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
#     plt.xlim(0, 300)  # 【修改】统一刻度
#
#     # ============ Step 4: Gaussian Smoothing (Manual Implementation) ============
#     plt.subplot(2, 3, 4)
#
#     # Simple Gaussian smoothing implementation
#     def simple_gaussian_smooth(data, sigma=2):
#         kernel_size = int(sigma * 4) + 1
#         kernel = np.exp(-np.linspace(-2, 2, kernel_size) ** 2 / (2 * sigma ** 2))
#         kernel = kernel / kernel.sum()
#
#         # Boundary handling
#         padded = np.pad(data, (kernel_size // 2, kernel_size // 2), mode='edge')
#         smoothed = np.convolve(padded, kernel, mode='valid')
#         return smoothed
#
#     hist_smoothed = simple_gaussian_smooth(hist_clipped, sigma=2)
#
#     plt.plot(bin_centers, hist_clipped, 'b-', alpha=0.5, linewidth=1, label='Clipped')
#     plt.plot(bin_centers, hist_smoothed, 'r-', alpha=0.8, linewidth=2, label='Smoothed')
#     plt.xlabel(f'{target_column} Value')
#     plt.ylabel('Count')
#     plt.title('4. Gaussian Smoothing Effect')
#     plt.legend(fontsize=8)
#     plt.grid(True, alpha=0.3)
#
#     plt.xlim(0, 300)
#
#     # ============ Step 5-6: Weight Calculation ============
#     plt.subplot(2, 3, 5)
#
#     # Calculate weights
#     weights_raw = 1.0 / (hist_smoothed + 1e-8)
#
#     # Normalize
#     weighted_mass = np.sum(hist_raw * weights_raw)
#     total_samples = np.sum(hist_raw)
#     norm_factor = total_samples / (weighted_mass + 1e-8)
#     weights_norm = weights_raw * norm_factor
#
#     # Safe clipping
#     weights_final = np.clip(weights_norm, 0.1, 50.0)
#
#     # Plot weight curve
#     plt.plot(bin_centers, weights_final, 'g-', linewidth=2)
#     plt.axhline(y=1.0, color='r', linestyle='--', linewidth=1.5, label='Baseline (1.0)')
#     plt.xlabel(f'{target_column} Value')
#     plt.ylabel('Weight')
#     plt.title('5. Final Weight Curve')
#     plt.legend(fontsize=8)
#     plt.grid(True, alpha=0.3)
#
#     # Add weight statistics
#     weight_stats = (f'Weight Stats:\n'
#                     f'Range: [{weights_final.min():.2f}, {weights_final.max():.2f}]\n'
#                     f'Mean: {weights_final.mean():.2f}')
#     plt.text(0.95, 0.05, weight_stats, transform=plt.gca().transAxes,
#              fontsize=8, verticalalignment='bottom', horizontalalignment='right',
#              bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
#     plt.xlim(0, 300)  # 【修改】统一刻度
#
#     # ============ Step 7: Weight Allocation Effect ============
#     plt.subplot(2, 3, 6)
#
#     # Sample weight allocation
#     sample_indices = np.random.choice(len(values), min(1000, len(values)), replace=False)
#     sample_values = values[sample_indices]
#
#     # Find corresponding weights
#     bin_indices = np.digitize(sample_values, fine_bins) - 1
#     bin_indices = np.clip(bin_indices, 0, len(weights_final) - 1)
#     sample_weights = weights_final[bin_indices]
#
#     # Scatter plot
#     scatter = plt.scatter(sample_values, sample_weights, c=sample_weights,
#                           cmap='viridis', s=20, alpha=0.6)
#     plt.colorbar(scatter, label='Weight Value')
#     plt.xlabel(f'{target_column} Value')
#     plt.ylabel('Allocated Weight')
#     plt.title('6. Weight Allocation Scatter')
#     plt.grid(True, alpha=0.3)
#
#     plt.xlim(0, 300)  # 【修改】统一刻度
#
#     plt.suptitle(f'Full Histogram Smoothing Process - {target_column}',
#                  fontsize=14, fontweight='bold', y=1.02)
#     plt.tight_layout()
#
#     # Save main chart
#     main_path = os.path.join(save_dir, f"histogram_smoothing_{target_column}.png")
#     plt.savefig(main_path, dpi=150, bbox_inches='tight')
#     plt.close()
#
#     print(f" ✓ Main chart saved: {main_path}")
#
#     # ============ Create Extra Detailed Clipping Chart ============
#     create_detailed_clipping_chart(values, fine_bins, hist_raw, hist_clipped,
#                                    target_column, save_dir)
#
#     # ============ Create Weight Distribution Chart ============
#     create_weight_distribution_chart(values, fine_bins, weights_final,
#                                      target_column, save_dir)
#
# def save_plot(fig, path):
#     """安全保存单张图片并关闭画布"""
#     try:
#         fig.savefig(path, dpi=150, bbox_inches='tight')
#         plt.close(fig)
#         return True
#     except PermissionError:
#         print(f"  ✗ 无法保存 {path}: 文件被占用，请关闭已打开的图片后再运行。")
#         plt.close(fig)
#         return False
#
# def create_detailed_clipping_chart(values, bins, hist_raw, hist_clipped,
#                                    target_column, save_dir):
#     """Create detailed clipping analysis chart"""
#     import numpy as np
#
#     bin_centers = (bins[:-1] + bins[1:]) / 2
#     min_len = min(len(bin_centers), len(hist_raw))
#
#     plt.figure(figsize=(15, 5))
#
#     # Subplot 1: Comparison before and after clipping
#     plt.subplot(1, 3, 1)
#
#     clip_range = (0, 1000)
#
#     # Identify areas needing clipping
#     clip_up_mask = hist_raw > clip_range[1]
#     clip_low_mask = hist_raw < clip_range[0]
#     normal_mask = ~(clip_up_mask | clip_low_mask)
#
#     # Plot different regions separately
#     if np.any(normal_mask):
#         plt.plot(bin_centers[normal_mask][:min_len], hist_raw[normal_mask][:min_len],
#                  'b.', markersize=3, alpha=0.5, label='Raw (No Clip)')
#         plt.plot(bin_centers[normal_mask][:min_len], hist_clipped[normal_mask][:min_len],
#                  'g.', markersize=3, alpha=0.5, label='Clipped (No Change)')
#
#     if np.any(clip_up_mask):
#         plt.plot(bin_centers[clip_up_mask][:min_len], hist_raw[clip_up_mask][:min_len],
#                  'r.', markersize=5, alpha=0.7, label='Raw (Upper Clip Needed)')
#         plt.plot(bin_centers[clip_up_mask][:min_len], hist_clipped[clip_up_mask][:min_len],
#                  'rx', markersize=6, alpha=0.7, label='Clipped (Upper Clipped)')
#
#     if np.any(clip_low_mask):
#         plt.plot(bin_centers[clip_low_mask][:min_len], hist_raw[clip_low_mask][:min_len],
#                  'orange', marker='.', markersize=5, alpha=0.7, label='Raw (Lower Clip Needed)')
#         plt.plot(bin_centers[clip_low_mask][:min_len], hist_clipped[clip_low_mask][:min_len],
#                  'orange', marker='x', markersize=6, alpha=0.7, label='Clipped (Lower Clipped)')
#
#     # Add clipping lines
#     plt.axhline(y=clip_range[0], color='orange', linestyle='--', linewidth=1.5, alpha=0.7)
#     plt.axhline(y=clip_range[1], color='red', linestyle='--', linewidth=1.5, alpha=0.7)
#
#     plt.xlabel(f'{target_column} Value')
#     plt.ylabel('Count')
#     plt.title(f'Detailed Clipping Points')
#     plt.legend(fontsize=7, ncol=2)
#     plt.grid(True, alpha=0.3)
#
#     # Subplot 2: Clipping Difference Histogram
#     plt.subplot(1, 3, 2)
#
#     clip_diff = hist_clipped - hist_raw
#
#     # Color code differences
#     colors = []
#     for i in range(min_len):
#         if clip_up_mask[i]:
#             colors.append('red')
#         elif clip_low_mask[i]:
#             colors.append('orange')
#         else:
#             colors.append('green')
#
#     plt.bar(range(min_len), clip_diff[:min_len], color=colors[:min_len], alpha=0.7)
#     plt.axhline(y=0, color='black', linestyle='-', linewidth=1)
#
#     plt.xlabel('Bin Index')
#     plt.ylabel('Clipping Difference (Clipped - Raw)')
#     plt.title('Clipping Difference Distribution')
#     plt.grid(True, alpha=0.3)
#
#     # Add legend
#     from matplotlib.patches import Patch
#     legend_elements = [Patch(facecolor='green', alpha=0.7, label='No Clip'),
#                        Patch(facecolor='orange', alpha=0.7, label='Lower Clip'),
#                        Patch(facecolor='red', alpha=0.7, label='Upper Clip')]
#     plt.legend(handles=legend_elements, fontsize=8)
#
#     # Subplot 3: Clipping Statistics
#     plt.subplot(1, 3, 3)
#
#     # Pie chart
#     sizes = [np.sum(normal_mask), np.sum(clip_up_mask), np.sum(clip_low_mask)]
#     labels = ['No Clip', 'Upper Clip', 'Lower Clip']
#     colors = ['green', 'red', 'orange']
#
#     wedges, texts, autotexts = plt.pie(sizes, labels=labels, colors=colors,
#                                        autopct='%1.1f%%', startangle=90)
#
#     for autotext in autotexts:
#         autotext.set_color('white')
#         autotext.set_fontweight('bold')
#
#     plt.title('Clipping Ratio Distribution')
#
#     plt.suptitle(f'Detailed Count Clipping Analysis - {target_column}', fontsize=12, fontweight='bold')
#     plt.tight_layout()
#
#     # Save chart
#     clip_path = os.path.join(save_dir, f"clipping_details_{target_column}.png")
#     plt.savefig(clip_path, dpi=150, bbox_inches='tight')
#     plt.close()
#
#     print(f"  ✓ Detailed clipping chart saved: {clip_path}")
#
#
# def create_weight_distribution_chart(values, bins, weights_final, target_column, save_dir):
#     """Create weight distribution chart"""
#
#     plt.figure(figsize=(12, 5))
#
#     # --- Subplot 1: Weight Distribution Histogram (左图：权重分布) ---
#     plt.subplot(1, 2, 1)
#
#     # Get weights for all samples
#     bin_indices = np.digitize(values, bins) - 1
#     bin_indices = np.clip(bin_indices, 0, len(weights_final) - 1)
#     sample_weights = weights_final[bin_indices]
#
#     # 【关键修改 1】: log=True 开启对数纵轴，bins增加到50以获得更细的粒度
#     n, bins_hist, patches = plt.hist(sample_weights, bins=50, color='purple',
#                                      alpha=0.7, edgecolor='black', log=True)
#
#     plt.xlabel('Weight Value')
#     plt.ylabel('Number of Samples (Log Scale)')  # 更新标签提示是对数轴
#     plt.title(f'{target_column} - Weight Distribution')
#
#     # 【关键修改 2】: 开启 y 轴网格，方便看清对数刻度
#     plt.grid(True, which="both", ls="-", alpha=0.2)
#
#     # Add statistics (增加 Max 值显示)
#     stats_text = (f"Samples: {len(sample_weights):,}\n"
#                   f"Mean: {sample_weights.mean():.2f}\n"
#                   f"Median: {np.median(sample_weights):.2f}\n"
#                   f"Max: {sample_weights.max():.2f}\n"  # 新增最大值
#                   f"Std Dev: {sample_weights.std():.2f}")
#
#     plt.text(0.95, 0.95, stats_text, transform=plt.gca().transAxes,
#              fontsize=9, verticalalignment='top', horizontalalignment='right',
#              bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
#
#     # --- Subplot 2: Weight vs Data Density (右图：权重与密度对比) ---
#     plt.subplot(1, 2, 2)
#
#     # Dual axis plot
#     ax1 = plt.gca()
#     ax2 = ax1.twinx()
#
#     # Data density
#     n_density, bins_density, _ = ax2.hist(values, bins=50, color='lightgray',
#                                           alpha=0.3, label='Data Density')
#     ax2.set_ylabel('Data Density', color='gray')
#     ax2.tick_params(axis='y', labelcolor='gray')
#
#     # Weight curve (simplified view)
#     bin_centers = (bins[:-1] + bins[1:]) / 2
#
#     # 确保维度匹配，防止绘图报错
#     limit_len = min(len(bin_centers), len(weights_final))
#
#     ax1.plot(bin_centers[:limit_len], weights_final[:limit_len],
#              color='blue', linewidth=2, label='Weight Curve')
#     ax1.set_xlabel(f'{target_column} Value')
#     ax1.set_ylabel('Weight', color='blue')
#     ax1.set_title(f'{target_column} - Weight vs Data Density')
#     ax1.tick_params(axis='y', labelcolor='blue')
#     ax1.grid(True, alpha=0.3)
#
#     # Merge legends
#     lines1, labels1 = ax1.get_legend_handles_labels()
#     lines2, labels2 = ax2.get_legend_handles_labels()
#     ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=8)
#
#     plt.suptitle(f'Weight Distribution Analysis - {target_column}', fontsize=12, fontweight='bold')
#     plt.tight_layout()
#
#     # Save chart
#     weight_path = os.path.join(save_dir, f"weight_analysis_{target_column}.png")
#     plt.savefig(weight_path, dpi=150, bbox_inches='tight')
#     plt.close()
#
#     print(f"  ✓ Weight analysis chart saved: {weight_path}")
#
#
# def basic_histogram_smoothing_visualization(data, target_column, base_dir):
#     if target_column not in data.columns:
#         return
#
#     values = data[target_column].dropna().values.astype(float)
#     if len(values) == 0: return
#
#     # 创建每个变量的专属子文件夹
#     target_dir = os.path.join(base_dir, target_column)
#     os.makedirs(target_dir, exist_ok=True)
#     print(f"\n正在处理 {target_column}，结果保存至: {target_dir}")
#
#     # 设置全局 X 轴参数
#     X_LIMIT = (0, 300)
#     X_TICKS = [0, 50, 100, 150, 200, 250, 300]
#
#     # --- 预计算数据 ---
#     bin_width = (values.max() - values.min()) / 200
#     if bin_width == 0: bin_width = 1
#     fine_bins = np.arange(values.min() - bin_width * 2, values.max() + bin_width * 2, bin_width)
#     hist_raw, _ = np.histogram(values, bins=fine_bins)
#     bin_centers = (fine_bins[:-1] + fine_bins[1:]) / 2
#
#     clip_range = (0, 1000)
#     hist_clipped = np.clip(hist_raw, clip_range[0], clip_range[1])
#
#     # 高斯平滑
#     def gaussian_smooth(data, sigma=2):
#         kernel_size = int(sigma * 4) + 1
#         kernel = np.exp(-np.linspace(-2, 2, kernel_size) ** 2 / (2 * sigma ** 2))
#         return np.convolve(np.pad(data, kernel_size // 2, mode='edge'), kernel / kernel.sum(), mode='valid')
#
#     hist_smoothed = gaussian_smooth(hist_clipped, sigma=2)
#     weights_raw = 1.0 / (hist_smoothed + 1e-8)
#     weights_norm = weights_raw * (len(values) / (np.sum(hist_raw * weights_raw) + 1e-8))
#     weights_final = np.clip(weights_norm, 0.1, 50.0)
#
#     # ============ 1. Raw Distribution ============
#     fig1 = plt.figure(figsize=(10, 8))  # 稍微调大画布以适应大字体
#     plt.hist(values, bins=50, color=COLOR_PRIMARY, edgecolor='white', linewidth=0.5, alpha=0.8)
#     plt.title(f'a. {target_column} Raw Distribution')  # 默认使用全局18号
#     plt.xlim(X_LIMIT)
#     plt.xticks(X_TICKS)
#     plt.grid(True, alpha=0.3)
#     save_plot(fig1, os.path.join(target_dir, '1_raw_distribution.png'))
#     # ============ 2. Fine Binning ============
#     fig2 = plt.figure(figsize=(10, 8))
#     plt.bar(bin_centers, hist_raw, width=bin_width * 0.8, color='navy', alpha=0.7)
#     plt.title(f'b. Fine Binning')
#     plt.xlim(X_LIMIT)
#     plt.xticks(X_TICKS)
#     plt.grid(True, alpha=0.3)
#     save_plot(fig2, os.path.join(target_dir, '2_fine_binning.png'))
#
#     # ============ 3. Count Clipping ============
#     fig3 = plt.figure(figsize=(10, 8))
#     plt.plot(bin_centers, hist_raw, 'b-', alpha=0.3, label='Raw')
#     plt.plot(bin_centers, hist_clipped, 'r-', alpha=0.8, label='Clipped')
#     plt.axhline(y=clip_range[1], color='red', linestyle='--', linewidth=1)
#     plt.title(f'c. Count Clipping')
#     plt.xlim(X_LIMIT)
#     plt.xticks(X_TICKS)
#     plt.legend()
#     clip_up = np.sum(hist_raw > clip_range[1])
#     clip_text = f'Upper Clip: {clip_up}\nThreshold: {clip_range[1]}'
#     plt.text(0.05, 0.95, clip_text, transform=plt.gca().transAxes,
#              fontsize=18, verticalalignment='top',
#              bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
#     plt.grid(True, alpha=0.3)
#     save_plot(fig3, os.path.join(target_dir, '3_count_clipping.png'))
#
#     # ============ 4. Gaussian Smoothing ============
#     fig4 = plt.figure(figsize=(10, 8))
#     plt.plot(bin_centers, hist_clipped, 'b-', alpha=0.3)
#     plt.plot(bin_centers, hist_smoothed, 'r-', linewidth=2)
#     plt.title('d. Gaussian Smoothing Effect')
#     plt.xlim(X_LIMIT)
#     plt.xticks(X_TICKS)
#     plt.grid(True, alpha=0.3)
#     save_plot(fig4, os.path.join(target_dir, '4_gaussian_smoothing.png'))
#
#     # ============ 5. Final Weight Curve ============
#     fig5 = plt.figure(figsize=(10, 8))
#     plt.plot(bin_centers, weights_final, 'g-', linewidth=2)
#     plt.axhline(y=1.0, color='r', linestyle='--')
#     plt.title('e. Final Weight Curve')
#     plt.xlim(X_LIMIT)
#     plt.xticks(X_TICKS)
#     plt.grid(True, alpha=0.3)
#     save_plot(fig5, os.path.join(target_dir, '5_weight_curve.png'))
#
#     # ============ 6. Weight Allocation Scatter (设置 50 区间) ============
#     # ============ 6. Weight Allocation Scatter (Arial 18pt & Intervals) ============
#     fig6 = plt.figure(figsize=(10, 8))  # 18号字建议使用 10x8 尺寸防止溢出
#
#     # 样本抽样与权重映射
#     sample_idx = np.random.choice(len(values), min(1000, len(values)), replace=False)
#     s_val = values[sample_idx]
#     s_weight = weights_final[np.clip(np.digitize(s_val, fine_bins) - 1, 0, len(weights_final) - 1)]
#
#     # 绘图
#     sc = plt.scatter(s_val, s_weight, c=s_weight, cmap='viridis', s=20, alpha=0.6)
#     cb = plt.colorbar(sc)
#     cb.set_label('Weight Value', fontsize=18)
#     cb.ax.tick_params(labelsize=18)
#
#     # --- 标题与坐标轴 (自动应用全局18号) ---
#     plt.title('f. Weight Allocation Scatter')
#     plt.xlabel(f'{target_column} Value')
#     plt.ylabel('Allocated Weight')
#
#     plt.xlim(X_LIMIT)  # 0-300
#     plt.xticks(X_TICKS)  # 0, 50, 100, 150, 200, 250, 300
#     plt.grid(True, alpha=0.3)
#
#     # 保存单张图片
#     save_plot(fig6, os.path.join(target_dir, '6_weight_allocation.png'))
#
# def create_summary_chart(data, results_dir):
#     """
#     Create optimized summary charts with modern aesthetics.
#     Uses Violin plots instead of simple boxplots and adds KDE to histograms.
#     """
#     import numpy as np
#     import seaborn as sns  # 如果没有安装seaborn，代码会自动回退到matplotlib
#
#     # 尝试设置更高级的绘图风格
#     try:
#         import seaborn as sns
#         sns.set_style("whitegrid")
#         sns.set_context("paper", font_scale=1.2)
#         has_seaborn = True
#         # 定义三种污染物的配色 (AQI: 黄/红, PM2.5: 蓝/紫, PM10: 绿/褐)
#         colors = {
#             'AQI': '#FF9F43',  # 橙色
#             'PM2.5': '#5F27CD',  # 紫色
#             'PM10': '#10AC84'  # 绿色
#         }
#     except ImportError:
#         has_seaborn = False
#         colors = {'AQI': 'orange', 'PM2.5': 'purple', 'PM10': 'green'}
#         print("  ⚠ Seaborn not found, using standard matplotlib style.")
#
#     targets = ['AQI', 'PM2.5', 'PM10']
#     available_targets = [t for t in targets if t in data.columns]
#
#     if len(available_targets) == 0:
#         return
#
#     # 设置画布大小
#     fig = plt.figure(figsize=(18, 5 * len(available_targets)))
#
#     # 定义子图网格布局
#     gs = fig.add_gridspec(len(available_targets), 3, wspace=0.25, hspace=0.3)
#
#     for idx, target in enumerate(available_targets):
#         values = data[target].dropna().values
#         color = colors.get(target, 'blue')
#
#         # --- 1. Enhanced Distribution Plot (Histogram + KDE) ---
#         ax1 = fig.add_subplot(gs[idx, 0])
#
#         # 绘制直方图
#         n, bins, patches = ax1.hist(values, bins=50, density=True, color=color,
#                                     alpha=0.3, edgecolor='none', label='Histogram')
#
#         # 尝试绘制平滑的密度曲线 (KDE)
#         try:
#             from scipy.stats import gaussian_kde
#             density = gaussian_kde(values)
#             xs = np.linspace(min(values), max(values), 200)
#             ax1.plot(xs, density(xs), color=color, lw=2.5, label='KDE Density')
#         except:
#             # 如果没有scipy，仅绘制直方图轮廓
#             ax1.hist(values, bins=50, density=True, histtype='step',
#                      color=color, lw=2, label='Outline')
#
#         ax1.set_xlabel(f'{target} Concentration', fontweight='bold')
#         ax1.set_ylabel('Density')
#         ax1.set_title(f'Distribution Analysis', loc='left', fontsize=12, fontweight='bold')
#         ax1.grid(True, linestyle='--', alpha=0.4)
#         ax1.legend(loc='upper right', frameon=False)
#
#         # --- 2. Violin Plot (Distribution + Boxplot) ---
#         ax2 = fig.add_subplot(gs[idx, 1])
#
#         if has_seaborn:
#             # 使用Seaborn绘制小提琴图，内部嵌套箱线图
#             sns.violinplot(y=values, ax=ax2, color=color, alpha=0.6, inner="box", linewidth=1.5)
#         else:
#             # Matplotlib 基础小提琴图
#             parts = ax2.violinplot(values, showmeans=True, showmedians=True)
#             for pc in parts['bodies']:
#                 pc.set_facecolor(color)
#                 pc.set_alpha(0.6)
#
#         ax2.set_ylabel(f'{target} Value')
#         ax2.set_title(f'Statistical Spread (Violin)', loc='left', fontsize=12, fontweight='bold')
#         ax2.grid(True, axis='y', linestyle='--', alpha=0.4)
#
#         # 在图上直接标注关键统计量
#         stats_text = (f"Max: {np.max(values):.1f}\n"
#                       f"Mean: {np.mean(values):.1f}\n"
#                       f"Median: {np.median(values):.1f}")
#         ax2.text(0.95, 0.95, stats_text, transform=ax2.transAxes,
#                  fontsize=10, ha='right', va='top',
#                  bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9, edgecolor='#dddddd'))
#
#         # --- 3. Cumulative Distribution Function (CDF) ---
#         ax3 = fig.add_subplot(gs[idx, 2])
#         sorted_values = np.sort(values)
#         cum_prob = np.arange(1, len(sorted_values) + 1) / len(sorted_values)
#
#         ax3.plot(sorted_values, cum_prob, color=color, linewidth=2.5)
#         ax3.fill_between(sorted_values, cum_prob, color=color, alpha=0.1)
#
#         # 标注 80% 和 95% 分位数
#         p80 = np.percentile(values, 80)
#         p95 = np.percentile(values, 95)
#
#         ax3.axvline(p80, color='gray', linestyle='--', alpha=0.6, linewidth=1)
#         ax3.text(p80, 0.5, f' 80%: {p80:.0f}', rotation=90, va='center', fontsize=9, color='gray')
#
#         ax3.axvline(p95, color='gray', linestyle='--', alpha=0.6, linewidth=1)
#         ax3.text(p95, 0.3, f' 95%: {p95:.0f}', rotation=90, va='center', fontsize=9, color='gray')
#
#         ax3.set_xlabel(f'{target} Value', fontweight='bold')
#         ax3.set_ylabel('Cumulative Probability')
#         ax3.set_title(f'Cumulative Probability', loc='left', fontsize=12, fontweight='bold')
#         ax3.grid(True, linestyle='--', alpha=0.4)
#
#     # 整体标题
#     fig.suptitle('Air Quality Dataset: Statistical Overview', fontsize=16, fontweight='bold', y=0.92)
#
#     # 保存
#     summary_path = os.path.join(results_dir, "data_summary_enhanced.png")
#     plt.savefig(summary_path, dpi=300, bbox_inches='tight')  # 提高到300dpi以获得出版级质量
#     plt.close()
#
#     print(f"✓ Enhanced summary chart saved: {summary_path}")
#
#
# def main():
#     """Main function"""
#     # Set file path
#     excel_path = r"F:\PM2.5_monitor\code\AQICNNLSTM-main\0517-1008ed.xlsx"
#
#     # Check if file exists
#     if not os.path.exists(excel_path):
#         print(f"Error: File does not exist - {excel_path}")
#         print("Please check if the file path is correct")
#         return
#
#     try:
#         # Load data
#         df = load_data_safely(excel_path)
#         if df is None:
#             return
#
#         # Process each target variable
#         targets = ['AQI', 'PM2.5', 'PM10']
#         results_dir = "histogram_smoothing_results__"
#
#         print(f"\nStarting processing for target variables...")
#         for target in targets:
#             if target in df.columns:
#                 target_dir = os.path.join(results_dir, target)
#                 basic_histogram_smoothing_visualization(df, target, target_dir)
#             else:
#                 print(f"  ⚠ Skipping {target}: Column does not exist")
#         results_dir = "histogram_smoothing_results"
#         for target in ['AQI', 'PM2.5', 'PM10']:
#             if target in df.columns:
#                 basic_histogram_smoothing_visualization(df, target, results_dir)
#
#
#         # Create summary chart
#         print(f"\nCreating summary chart...")
#         create_summary_chart(df, results_dir)
#
#         print(f"\n" + "=" * 80)
#         print("Processing Complete!")
#         print("=" * 80)
#         print(f"\nAll charts saved to: {results_dir}/")
#         print(f"Containing the following directories:")
#         for target in targets:
#             if target in df.columns:
#                 print(f"  - {target}/")
#         print(f"  - data_summary.png")
#
#     except KeyboardInterrupt:
#         print("\n\nProgram interrupted by user")
#     except Exception as e:
#         print(f"\nAn error occurred: {e}")
#         import traceback
#         traceback.print_exc()
#
#
# if __name__ == "__main__":
#     main()
import os
import sys
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import warnings
import seaborn as sns
from matplotlib.gridspec import GridSpec

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['OMP_NUM_THREADS'] = '1'
matplotlib.use('Agg')
warnings.filterwarnings('ignore')

# ── 全局字体与样式 ────────────────────────────────────────────
FONT_AXIS_TITLE = 18   # 轴标题
FONT_TICK       = 14   # 刻度标签
FONT_LEGEND     = 14
FONT_SUBPLOT    = 16   # 子图标题

matplotlib.rcParams.update({
    'font.family':           'sans-serif',
    'font.sans-serif':       ['Arial'],
    'axes.unicode_minus':    False,
    'axes.labelsize':        FONT_AXIS_TITLE,
    'axes.titlesize':        FONT_SUBPLOT,
    'xtick.labelsize':       FONT_TICK,
    'ytick.labelsize':       FONT_TICK,
    'legend.fontsize':       FONT_LEGEND,
    'axes.linewidth':        1.5,
    'xtick.major.width':     1.5,
    'ytick.major.width':     1.5,
    'xtick.direction':       'out',
    'ytick.direction':       'out',
    'axes.grid':             True,
    'grid.linestyle':        '--',
    'grid.alpha':            0.4,
    'grid.linewidth':        0.8,
    'figure.autolayout':     False,
})

# ── 配色 ─────────────────────────────────────────────────────
COLOR_PRIMARY   = '#4E79A7'
COLOR_SECONDARY = '#E15759'
COLOR_ACCENT    = '#59A14F'
COLOR_GRAY      = '#999999'

# ── X 轴统一设置 ──────────────────────────────────────────────
X_MAX   = 200
X_LIMIT = (0, X_MAX)
X_TICKS = [0, 50, 100, 150, 200]


def load_data_safely(excel_path):
    try:
        df = pd.read_excel(excel_path, engine='openpyxl')
        print(f"✓ 数据加载成功: {df.shape}")
        return df
    except Exception as e:
        print(f"✗ 数据加载失败: {e}")
        return None


def save_plot(fig, path):
    try:
        fig.savefig(path, dpi=300, bbox_inches='tight', pad_inches=0.15,
                    facecolor='white', edgecolor='none')
        plt.close(fig)
        print(f"  ✓ 已保存: {path}")
    except Exception as e:
        print(f"  ✗ 保存失败: {e}")
        plt.close(fig)


def style_ax(ax):
    """统一子图样式：去掉顶/右脊线，加粗剩余脊线"""
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.5)
    ax.spines['bottom'].set_linewidth(1.5)


def gaussian_smooth(data, sigma=2):
    kernel_size = int(sigma * 4) + 1
    kernel = np.exp(-np.linspace(-2, 2, kernel_size) ** 2 / (2 * sigma ** 2))
    return np.convolve(np.pad(data, kernel_size // 2, mode='edge'),
                       kernel / kernel.sum(), mode='valid')


def basic_histogram_smoothing_visualization(data, target_column, base_dir):
    if target_column not in data.columns:
        return

    # 裁剪至 X_MAX
    raw_vals = data[target_column].dropna().values.astype(float)
    values   = raw_vals[raw_vals <= X_MAX]
    if len(values) == 0:
        return

    target_dir = os.path.join(base_dir, target_column)
    os.makedirs(target_dir, exist_ok=True)

    # ── 预计算 ────────────────────────────────────────────────
    data_range = values.max() - values.min()
    bin_width  = data_range / 200 if data_range > 0 else 1
    fine_bins  = np.arange(values.min() - bin_width * 2,
                           values.max() + bin_width * 2 + bin_width,
                           bin_width)
    hist_raw, _   = np.histogram(values, bins=fine_bins)
    bin_centers   = (fine_bins[:-1] + fine_bins[1:]) / 2
    clip_range    = (0, 1000)
    hist_clipped  = np.clip(hist_raw, clip_range[0], clip_range[1])
    hist_smoothed = gaussian_smooth(hist_clipped, sigma=2)
    weights_raw   = 1.0 / (hist_smoothed + 1e-8)
    norm_factor   = len(values) / (np.sum(hist_raw * weights_raw) + 1e-8)
    weights_final = np.clip(weights_raw * norm_factor, 0.1, 50.0)

    # ════════════════════════════════════════════════════════
    # 六图合一（2×3 布局）
    # ════════════════════════════════════════════════════════
    fig = plt.figure(figsize=(22, 16))
    gs  = GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.32)

    # ── (a) Raw Distribution ──────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.hist(values, bins=60, color=COLOR_PRIMARY,
             edgecolor='white', linewidth=0.4, alpha=0.88)
    ax1.set_title(f'(a) {target_column} Raw Distribution',
                  loc='left', fontweight='bold', pad=10)
    ax1.set_xlabel(f'{target_column} Value (μg/m³)', labelpad=8)
    ax1.set_ylabel('Count', labelpad=8)
    ax1.set_xlim(X_LIMIT); ax1.set_xticks(X_TICKS)
    style_ax(ax1)

    # ── (b) Fine Binning ──────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.bar(bin_centers, hist_raw, width=bin_width * 0.88,
            color=COLOR_PRIMARY, alpha=0.88, linewidth=0)
    ax2.set_title('(b) Fine Binning', loc='left', fontweight='bold', pad=10)
    ax2.set_xlabel(f'{target_column} Value (μg/m³)', labelpad=8)
    ax2.set_ylabel('Count', labelpad=8)
    ax2.set_xlim(X_LIMIT); ax2.set_xticks(X_TICKS)
    style_ax(ax2)

    # ── (c) Count Clipping ────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(bin_centers, hist_raw,     color=COLOR_GRAY,      linestyle=':',
             linewidth=1.8, alpha=0.75, label='Original')
    ax3.plot(bin_centers, hist_clipped, color=COLOR_SECONDARY,
             linewidth=2.2, label='Clipped')
    ax3.axhline(y=clip_range[1], color='#C0392B', linestyle='--',
                linewidth=1.8, alpha=0.8)
    ax3.set_title('(c) Count Clipping Effect', loc='left', fontweight='bold', pad=10)
    ax3.set_xlabel(f'{target_column} Value (μg/m³)', labelpad=8)
    ax3.set_ylabel('Count', labelpad=8)
    ax3.set_xlim(X_LIMIT); ax3.set_xticks(X_TICKS)
    clip_up = int(np.sum(hist_raw > clip_range[1]))
    ax3.text(0.97, 0.96, f'Clipped bins: {clip_up}',
             transform=ax3.transAxes, fontsize=FONT_TICK,
             va='top', ha='right',
             bbox=dict(boxstyle='round,pad=0.35', facecolor='white',
                       alpha=0.85, edgecolor='#CCCCCC', linewidth=0.8))
    ax3.legend(frameon=False, loc='upper right',
               bbox_to_anchor=(0.97, 0.80), fontsize=FONT_LEGEND)
    style_ax(ax3)

    # ── (d) Gaussian Smoothing ────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(bin_centers, hist_clipped,  color=COLOR_PRIMARY,  linestyle='--',
             linewidth=1.8, alpha=0.65, label='Clipped')
    ax4.plot(bin_centers, hist_smoothed, color=COLOR_ACCENT,
             linewidth=2.5, label='Smoothed')
    ax4.set_title('(d) Gaussian Smoothing Effect', loc='left', fontweight='bold', pad=10)
    ax4.set_xlabel(f'{target_column} Value (μg/m³)', labelpad=8)
    ax4.set_ylabel('Count', labelpad=8)
    ax4.set_xlim(X_LIMIT); ax4.set_xticks(X_TICKS)
    ax4.legend(frameon=False, loc='upper right',
               bbox_to_anchor=(0.97, 0.96), fontsize=FONT_LEGEND)
    style_ax(ax4)

    # ── (e) Final Weight Curve ────────────────────────────
    ax5 = fig.add_subplot(gs[2, 0])
    ax5.plot(bin_centers, weights_final, color=COLOR_PRIMARY,
             linewidth=2.8, label='Final Weight')
    ax5.axhline(y=1.0, color='#C0392B', linestyle='--',
                linewidth=1.8, alpha=0.85, label='Baseline (w=1)')
    ax5.set_title('(e) Final Weight Curve', loc='left', fontweight='bold', pad=10)
    ax5.set_xlabel(f'{target_column} Value (μg/m³)', labelpad=8)
    ax5.set_ylabel('Sample Weight', labelpad=8)
    ax5.set_xlim(X_LIMIT); ax5.set_xticks(X_TICKS)
    ax5.legend(frameon=False, loc='upper right',
               bbox_to_anchor=(0.97, 0.96), fontsize=FONT_LEGEND)
    stats_txt = (f'Min:  {weights_final.min():.2f}\n'
                 f'Max: {weights_final.max():.2f}\n'
                 f'Mean: {weights_final.mean():.2f}')
    ax5.text(0.97, 0.08, stats_txt, transform=ax5.transAxes,
             fontsize=FONT_TICK, va='bottom', ha='right', family='monospace',
             bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                       alpha=0.85, edgecolor='#CCCCCC', linewidth=0.8))
    style_ax(ax5)

    # ── (f) Weight Allocation Scatter ─────────────────────
    ax6 = fig.add_subplot(gs[2, 1])
    rng       = np.random.default_rng(42)
    s_idx     = rng.choice(len(values), min(3000, len(values)), replace=False)
    s_val     = values[s_idx]
    s_w_idx   = np.clip(np.digitize(s_val, fine_bins) - 1, 0, len(weights_final) - 1)
    s_weight  = weights_final[s_w_idx]
    sc = ax6.scatter(s_val, s_weight, c=s_weight, cmap='viridis',
                     s=22, alpha=0.65, edgecolors='none', linewidths=0)
    cb = fig.colorbar(sc, ax=ax6, pad=0.02, shrink=0.92)
    cb.set_label('Weight Value', fontsize=FONT_AXIS_TITLE, labelpad=10)
    cb.ax.tick_params(labelsize=FONT_TICK)
    ax6.set_title('(f) Weight Allocation Scatter', loc='left', fontweight='bold', pad=10)
    ax6.set_xlabel(f'{target_column} Value (μg/m³)', labelpad=8)
    ax6.set_ylabel('Sample Weight', labelpad=8)
    ax6.set_xlim(X_LIMIT); ax6.set_xticks(X_TICKS)
    style_ax(ax6)

    save_plot(fig, os.path.join(target_dir, f'{target_column}_smoothing_panel.png'))


# ── 汇总统计图 ─────────────────────────────────────────────────
def create_summary_chart(data, results_dir):
    targets = [t for t in ['PM2.5', 'PM10', 'PM20'] if t in data.columns]
    if not targets:
        return

    fig = plt.figure(figsize=(22, 7 * len(targets)))
    gs  = GridSpec(len(targets), 3, figure=fig, hspace=0.45, wspace=0.32)

    for idx, target in enumerate(targets):
        vals  = data[target].dropna().values.astype(float)
        vals  = vals[vals <= X_MAX]
        color = COLOR_PRIMARY

        ax1 = fig.add_subplot(gs[idx, 0])
        sns.histplot(vals, bins=50, kde=True, color=color, ax=ax1, alpha=0.80,
                     line_kws={'linewidth': 2.2})
        ax1.set_title(f'({chr(97+idx*3)}) {target} Distribution',
                      loc='left', fontweight='bold')
        ax1.set_xlabel(f'{target} Value (μg/m³)', labelpad=8)
        ax1.set_ylabel('Count', labelpad=8)
        ax1.set_xlim(X_LIMIT); ax1.set_xticks(X_TICKS)
        style_ax(ax1)

        ax2 = fig.add_subplot(gs[idx, 1])
        sns.violinplot(y=vals, ax=ax2, color=color, inner='box',
                       linewidth=1.8, saturation=0.85)
        ax2.set_title(f'({chr(98+idx*3)}) {target} Statistical Spread',
                      loc='left', fontweight='bold')
        ax2.set_ylabel(f'{target} Value (μg/m³)', labelpad=8)
        style_ax(ax2)

        ax3 = fig.add_subplot(gs[idx, 2])
        sorted_vals = np.sort(vals)
        ax3.plot(sorted_vals, np.linspace(0, 1, len(vals)),
                 color=color, lw=2.5)
        ax3.fill_between(sorted_vals, np.linspace(0, 1, len(vals)),
                         alpha=0.12, color=color)
        ax3.set_title(f'({chr(99+idx*3)}) {target} CDF',
                      loc='left', fontweight='bold')
        ax3.set_xlabel(f'{target} Value (μg/m³)', labelpad=8)
        ax3.set_ylabel('Cumulative Probability', labelpad=8)
        ax3.set_xlim(X_LIMIT); ax3.set_xticks(X_TICKS)
        style_ax(ax3)

    fig.suptitle('Air Quality Dataset: Statistical Overview',
                 fontsize=22, fontweight='bold', y=1.01)
    save_plot(fig, os.path.join(results_dir, 'data_summary.png'))


def main():
    excel_path = r"F:\PM2.5_monitor\code\AQICNNLSTM-main\dataall\0527-1008.xlsx"
    df = load_data_safely(excel_path)
    if df is not None:
        base_dir = "histogram_smoothing_results_v2"
        os.makedirs(base_dir, exist_ok=True)
        for t in ['PM2.5', 'PM10', 'PM20']:
            basic_histogram_smoothing_visualization(df, t, base_dir)
        create_summary_chart(df, base_dir)
    print("\n" + "=" * 60 + "\n所有图表处理完成！\n" + "=" * 60)


if __name__ == "__main__":
    main()