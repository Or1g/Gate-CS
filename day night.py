import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from matplotlib.gridspec import GridSpec

# ==========================================
# 1. 环境配置与高对比度预设
# ==========================================
plt.rcParams.update({
    'font.family': 'Arial',
    'axes.unicode_minus': False,
    'savefig.dpi': 500,
    'font.size': 14
})

# 加载数据 (请确保路径正确)
file_path = r'F:\PM2.5_monitor\code\AQICNNLSTM-main\dataall\prediction_results PM20.csv'
df = pd.read_csv(file_path)
df['timestamp'] = pd.to_datetime(df['timestamp'])
df['hour'] = df['timestamp'].dt.hour
df['Period'] = df['hour'].apply(lambda x: 'Daylight' if 6 <= x < 18 else 'Night')

# 【优化】下标完全 LaTeX 规范化
analysis_configs = [
    {'label': 'PM$_{2.5}$', 'true': 'True_PM2.5', 'pred': 'Pred_PM2.5', 'err': 'PM2.5 error', 'day_color': '#D35400',
     'night_color': '#2C3E50'},
    {'label': 'PM$_{10}$', 'true': 'True_PM10', 'pred': 'Pred_PM10', 'err': 'PM10 error', 'day_color': '#1E8449',
     'night_color': '#17202A'},
    {'label': 'PM$_{20}$', 'true': 'True_PM20', 'pred': 'Pred_PM20', 'err': 'PM20 error', 'day_color': '#2E86C1',
     'night_color': '#1B2631'}
]


def stratified_sample(group, n=1200):
    return group if len(group) <= n else group.sample(n=n, random_state=42)


# ==========================================
# 2. 核心绘图函数
# ==========================================


def draw_integrated_panel(df, config, fig, inner_gs):
    label = config['label']
    target_true, target_pred, target_error = config['true'], config['pred'], config['err']

    # 坐标轴定义
    ax_joint = fig.add_subplot(inner_gs[1:4, 0:3])
    ax_marg_x = fig.add_subplot(inner_gs[0, 0:3], sharex=ax_joint)
    ax_marg_y = fig.add_subplot(inner_gs[1:4, 3], sharey=ax_joint)
    ax_polar = fig.add_subplot(inner_gs[0:2, 3:5], projection='polar')

    df_plot = df.copy()
    df_plot['Current Res'] = df_plot[target_pred] - df_plot[target_true]
    color_map = {'Daylight': config['day_color'], 'Night': config['night_color']}

    # --- A. 诊断矩阵部分 ---
    for period, color in color_map.items():
        subset_full = df_plot[df_plot['Period'] == period].copy()
        subset_sampled = stratified_sample(subset_full, n=1000)

        # 散点与回归线 (CI=95%)
        ax_joint.scatter(subset_sampled[target_true], subset_sampled['Current Res'],
                         s=15, alpha=0.35 if period == 'Daylight' else 0.2,
                         color=color, edgecolor='none', label=period)

        sns.regplot(x=target_true, y='Current Res', data=subset_full, ax=ax_joint,
                    scatter=False, ci=95, color=color,
                    line_kws={'lw': 3 if period == 'Daylight' else 2.5, 'ls': '-' if period == 'Daylight' else '--'})

        # 边缘密度
        sns.kdeplot(subset_full[target_true], ax=ax_marg_x, fill=True, color=color, alpha=0.15)
        sns.kdeplot(y=subset_full['Current Res'], ax=ax_marg_y, fill=True, color=color, alpha=0.15)
        # 修改上方边缘图 (ax_marg_x) 的 Y 轴标签 (即 Density)
        ax_marg_x.set_ylabel('Density', fontweight='bold', fontsize=12, family='Arial')
    # 统计修饰
    ax_joint.axhline(0, color='#7F8C8D', lw=1.5, zorder=1)
    ax_joint.set_xlabel(f'Measured {label} ($\mu g/m^3$)', fontweight='bold')
    ax_joint.set_ylabel('Residual Error', fontweight='bold')
    ax_joint.grid(True, ls=':', alpha=0.5)


    # 【修复】Marginal X-axis 标签：确保显示下标
    ax_marg_x.set_xlabel(f'True {label}', fontweight='bold', fontsize=14)
    # 调大标题 pad，彻底解决重叠
    ax_marg_x.set_title(f'Comprehensive Diagnostic Framework for {label}', fontsize=14, fontweight='bold', pad=35)


    # 【新增】性能指标看板
    mae_val = df_plot[target_error].mean()
    rmse_val = np.sqrt((df_plot['Current Res'] ** 2).mean())
    r2_val = stats.pearsonr(df_plot[target_true], df_plot[target_pred])[0] ** 2

    stats_text = f'$R^2$: {r2_val:.3f}\nMAE: {mae_val:.2f}\nRMSE: {rmse_val:.2f}'
    ax_joint.text(0.05, 0.12, stats_text, transform=ax_joint.transAxes, fontsize=12,
                  fontweight='bold', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='#D5D8DC'))

    ax_marg_x.set_title(f'Comprehensive Diagnostic Framework for {label}', fontsize=14, fontweight='bold', pad=15)
    plt.setp(ax_marg_x.get_xticklabels(), visible=False)
    plt.setp(ax_marg_y.get_yticklabels(), visible=False)

    # --- B. 极坐标部分：基于光照强度的动态颜色优化 ---
    try:
        hr_stats = df_plot.groupby('hour', observed=False)[target_error].agg(['mean', 'std'])
        theta = np.linspace(0, 2 * np.pi, 24, endpoint=False)

        # 1. 计算模拟“光照强度”映射 (0h最黑, 12h最白)
        # 使用 cos 函数：0h(0) -> cos=1, 12h(pi) -> cos=-1
        # 归一化到 0-1 之间，0代表深夜，1代表正午
        light_intensity = 0.5 * (1 - np.cos(theta))

        # 2. 生成颜色序列：使用 'bone' (深蓝黑到白) 或 'gnuplot2'
        # 我们稍微缩放一下范围 [0.1, 0.95]，避免纯黑导致看不见边框
        cmap = plt.get_cmap('bone')
        bar_colors = [cmap(0.1 + 0.85 * li) for li in light_intensity]

        # 3. 绘制彩色柱状图 (MAE)
        # 设置较高的 alpha 和 edgecolor 确保对比度
        bars = ax_polar.bar(theta, hr_stats['mean'], width=0.22,
                            color=bar_colors, alpha=0.9, edgecolor='#5D6D7E',
                            lw=0.8, label='Hourly MAE (Light-coded)')

        # 4. 趋势线 (为了在黑白背景上都清晰，建议用亮色或强对比色，如珊瑚红)
        ax_polar.plot(np.append(theta, theta[0]), np.append(hr_stats['mean'], hr_stats['mean'][0]),
                      color='#E74C3C', lw=2.5, marker='o', ms=4,
                      markerfacecolor='white', markeredgewidth=1.5, label='Mean Trend')

        # 5. 标准差波动带
        ax_polar.fill_between(theta, hr_stats['mean'] - 0.2 * hr_stats['std'],
                              hr_stats['mean'] + 0.2 * hr_stats['std'],
                              color=config['day_color'], alpha=0.15, label='$\pm0.2\sigma$ Band')

        # 6. 昼夜区间标注 (背景弱化，作为辅助)
        day_range = np.linspace(6 * np.pi / 12, 18 * np.pi / 12, 100)
        ax_polar.fill_between(day_range, 0, hr_stats['mean'].max() * 1.5,
                              color='#F1C40F', alpha=0.06, label='Daylight (6h-18h)')

        # 【坐标轴增强】
        ax_polar.set_theta_zero_location('N')  # 0点向上
        ax_polar.set_theta_direction(-1)  # 顺时针
        ax_polar.set_xticks(theta)

        # 仅显示关键时间节点
        time_labels = [f'{i}h' if i % 4 == 0 else '' for i in range(24)]
        ax_polar.set_xticklabels(time_labels, fontsize=12, fontweight='bold')

        # 径向轴修饰
        ax_polar.set_rlabel_position(180)
        ax_polar.tick_params(axis='y', labelsize=8, colors='#7F8C8D')
        ax_polar.set_title('Cyclic Error vs. Light Intensity', fontsize=13, fontweight='bold', pad=30)

        # 极坐标专用图例 (整理顺序，确保展示清晰)
        ax_polar.legend(loc='lower center', bbox_to_anchor=(0.65, -0.25),
                        ncol=2, fontsize=14, frameon=False)

    except Exception as e:
        print(f"Polar Plot Error: {e}")


# ==========================================
# 3. 批量生成与大图拼合
# ==========================================
big_fig = plt.figure(figsize=(18, 30))
outer_gs = GridSpec(3, 1, figure=big_fig, hspace=0.3)

for i, config in enumerate(analysis_configs):
    inner_gs = outer_gs[i].subgridspec(5, 5, hspace=0, wspace=0)
    draw_integrated_panel(df, config, big_fig, inner_gs)

    # 单独保存每一类的子图 (带规范下标名)
    single_fig = plt.figure(figsize=(16, 12))
    single_gs = GridSpec(5, 5, figure=single_fig, hspace=0, wspace=0)
    draw_integrated_panel(df, config, single_fig, single_gs)

    # 清理文件名标签
    clean_label = config['label'].replace('$', '').replace('{', '').replace('}', '').replace('_', '')
    single_fig.savefig(f"Professional_Analysis_{clean_label}.png", bbox_inches='tight', dpi=500)
    plt.close(single_fig)

# 保存 3x1 纵向对比总图
big_fig.savefig('Final_Academic_Matrix_Triptych.png', bbox_inches='tight', dpi=500)
plt.show()

print("✅ 绘图完成：极坐标已强化说明，PM10/20下标已优化。")
