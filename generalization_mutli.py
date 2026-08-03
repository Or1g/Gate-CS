import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import os
from tqdm import tqdm
from torch.utils.data import DataLoader
from datetime import datetime

# 导入您附件中的模块
from fusiongenerator_mut import DataGenerator
from fusionmodel_mut import Gate_CS
from fusionregression_mut import load_attributes2, calculate_metrics, AdvancedVisualizer

# ==========================================
# 核心配置
# ==========================================
CONFIG = {
    # 1. 模型权重路径
    "checkpoint_path": r"D:/lqy/code/AQICNNLSTM-main/FUSION/best_model_200.pth",

    # 2. 待测试的新数据集路径
    "test_image_dir": r"D:\lqy\code\AQICNNLSTM-main\dataall\right",
    "test_excel_path": r"D:\lqy\code\AQICNNLSTM-main\dataall\righted.xlsx",

    # 3. 训练集的标准化参数 (必须与训练时一致)
    "stats": {
        "aqi": {"mean": 46.2628, "std": 26.8190},
        "pm2": {"mean": 29.1042, "std": 21.6525},
        "pm10": {"mean": 42.2855, "std": 25.4977}
    },

    # 4. 输出配置
    "output_dir": f"mut_inference_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
    "batch_size": 32,
    "device": "cuda" if torch.cuda.is_available() else "cpu"
}


def run_inference():
    os.makedirs(CONFIG["output_dir"], exist_ok=True)
    device = torch.device(CONFIG["device"])

    # 1. 加载数据并准备标签
    print(f"[INFO] 正在从 Excel 加载数据: {CONFIG['test_excel_path']}")
    attr_dict = load_attributes2(CONFIG["test_excel_path"])

    test_filenames = list(attr_dict.keys())
    test_paths = [os.path.join(CONFIG["test_image_dir"], f) for f in test_filenames]
    test_times = np.array([attr_dict[f]["time_vec"] for f in test_filenames])

    # 提取并归一化标签用于 DataGenerator
    raw_labels = {
        "aqi": np.array([attr_dict[f]["label"][0] for f in test_filenames]),
        "pm2": np.array([attr_dict[f]["label"][1] for f in test_filenames]),
        "pm10": np.array([attr_dict[f]["label"][2] for f in test_filenames])
    }

    # 归一化输入（模型期望的是 Z-Score 输入）
    norm_aqi = (raw_labels["aqi"] - CONFIG["stats"]["aqi"]["mean"]) / (CONFIG["stats"]["aqi"]["std"] + 1e-8)
    norm_pm2 = (raw_labels["pm2"] - CONFIG["stats"]["pm2"]["mean"]) / (CONFIG["stats"]["pm2"]["std"] + 1e-8)
    norm_pm10 = (raw_labels["pm10"] - CONFIG["stats"]["pm10"]["mean"]) / (CONFIG["stats"]["pm10"]["std"] + 1e-8)

    # --- 修复：初始化 DataGenerator 和 DataLoader ---
    test_dataset = DataGenerator(
        images=test_paths,
        labels=[norm_aqi, norm_pm2, norm_pm10],
        times=test_times,
        shuffle=False,
        aug=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    # 2. 初始化模型
    print("[INFO] 正在初始化 Gate_CS 模型...")
    model = Gate_CS(dropout=0.3)

    # 3. 加载权重并过滤冗余键 (处理 attn_cache 报错)
    print(f"[INFO] 正在从 {CONFIG['checkpoint_path']} 加载权重...")
    checkpoint = torch.load(CONFIG["checkpoint_path"], map_location=device)
    state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint

    from collections import OrderedDict
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k[7:] if k.startswith('module.') else k
        if "attn_cache" in name: continue  # 过滤掉导致报错的冗余键
        new_state_dict[name] = v

    model.load_state_dict(new_state_dict, strict=False)
    model.to(device)
    model.eval()

    # 4. 执行推理
    print(f"[INFO] 开始在 {len(test_paths)} 个样本上进行推理...")
    results = {
        "pred_aqi": [], "pred_pm2": [], "pred_pm10": [],
        "clip_w": [], "svit_w": []
    }

    model.eval()  # 确保模型处于评估模式
    with torch.no_grad():
        # 修复点：将 (imgs, times), _ 修改为 imgs, _
        # 因为 DataGenerator.__getitem__ 返回的是 (tensor, label_list)
        for imgs, _ in tqdm(test_loader, desc="Inference"):
            imgs = imgs.to(device)

            # Gate_CS.forward 只接收图像张量
            aqi_p, pm2_p, pm10_p, cw, sw = model(imgs)

            results["pred_aqi"].extend(aqi_p.cpu().numpy().flatten())
            results["pred_pm2"].extend(pm2_p.cpu().numpy().flatten())
            results["pred_pm10"].extend(pm10_p.cpu().numpy().flatten())
            results["clip_w"].extend(cw.cpu().numpy().flatten())
            results["svit_w"].extend(sw.cpu().numpy().flatten())

    # 5. 反归一化：转回真实物理值
    final_preds_aqi = np.array(results["pred_aqi"]) * CONFIG["stats"]["aqi"]["std"] + CONFIG["stats"]["aqi"]["mean"]
    final_preds_pm2 = np.array(results["pred_pm2"]) * CONFIG["stats"]["pm2"]["std"] + CONFIG["stats"]["pm2"]["mean"]
    final_preds_pm10 = np.array(results["pred_pm10"]) * CONFIG["stats"]["pm10"]["std"] + CONFIG["stats"]["pm10"]["mean"]

    # 6. 计算指标并保存
    # 修正：使用 raw_labels["pm2"] 而非不存在的变量名
    metrics_pm2 = calculate_metrics(raw_labels["pm2"], final_preds_pm2)
    print(f"\n[RESULTS] PM2.5 性能指标: {metrics_pm2}")

    # 保存结果 CSV
    pd.DataFrame({
        "Image_Name": test_filenames,
        "True_AQI": raw_labels["aqi"],
        "Pred_AQI": np.round(final_preds_aqi, 1),
        "True_PM2.5": raw_labels["pm2"],
        "Pred_PM2.5": np.round(final_preds_pm2, 1),
        "True_PM10": raw_labels["pm10"],
        "Pred_PM10": np.round(final_preds_pm10, 1),
        "CLIP_Weight": results["clip_w"],
        "SparseViT_Weight": results["svit_w"]
    }).to_csv(os.path.join(CONFIG["output_dir"], "inference_predictions.csv"), index=False, encoding='utf-8-sig')

    # 7. 生成可视化报告
    print("[INFO] 正在生成可视化诊断图表...")
    adv_viz = AdvancedVisualizer(CONFIG["output_dir"])
    adv_viz.plot_regression_density(raw_labels["pm2"], final_preds_pm2, "PM2.5")
    adv_viz.plot_residual_analysis(raw_labels["pm2"], final_preds_pm2, "PM2.5")

    timestamps = [attr_dict[f]["time"] for f in test_filenames]
    adv_viz.plot_temporal_error_heatmap(timestamps, raw_labels["pm2"], final_preds_pm2, "PM2.5")

    print(f"\n[DONE] 推理完成！结果保存在: {CONFIG['output_dir']}")


if __name__ == "__main__":
    run_inference()