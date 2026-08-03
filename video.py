import os
import torch
import cv2
import numpy as np
import pandas as pd
import torchvision.transforms as T
from PIL import Image
from datetime import datetime, timedelta
from fusionmodel import Gate_CS
from tqdm import tqdm

# --- 1. 配置区域 ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CKPT_PATH = "D:/lqy/code/AQICNNLSTM-main/FUSION/best_model_weights_only.pth"

# 修改这里：指定输入视频文件夹和输出结果文件夹
INPUT_DIR = r"F:\PM2.5_monitor\code\AQICNNLSTM-main\dataall\10minute-record"
OUTPUT_DIR = os.path.join(INPUT_DIR, "inference_results")

# 如果输出目录不存在则创建
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# 统计量 (必须与训练一致)
STATS = {
    "pm20": {"mean": 44.3028, "std": 22.9726},
    "pm2.5": {"mean": 22.6062, "std": 15.0066},
    "pm10": {"mean": 45.8047, "std": 24.6553}
}

# --- 2. 预处理 ---
transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711])
])


def load_model():
    model = Gate_CS(dropout=0.0)
    state_dict = torch.load(CKPT_PATH, map_location=DEVICE)
    if 'model_state_dict' in state_dict:
        state_dict = state_dict['model_state_dict']
    model.load_state_dict(state_dict, strict=False)
    model.to(DEVICE).eval()
    return model


# --- 3. 核心单视频处理函数 ---
def process_single_video(model, video_path, output_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] 无法打开视频: {video_path}")
        return

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 尝试从文件名解析起始时间，如果失败则默认当前时间
    # 假设文件名格式包含: Tenerife_Beach_20260321_153000.mp4
    filename = os.path.basename(video_path)
    try:
        # 简单正则表达式或字符串分割寻找时间戳
        time_part = filename.split('_')[-1].split('.')[0]
        date_part = filename.split('_')[-2]
        start_dt = datetime.strptime(f"{date_part}_{time_part}", "%Y%m%d_%H%M%S")
    except:
        start_dt = datetime.now()

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_count = 0
    skip_frames = 2
    preds = {"pm20": 0.0, "pm2.5": 0.0, "pm10": 0.0}

    with tqdm(total=total_frames, desc=f"处理: {filename[:20]}...", leave=False) as pbar:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break

            current_dt = start_dt + timedelta(seconds=frame_count / fps)

            if frame_count % (skip_frames + 1) == 0:
                img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img_tensor = transform(Image.fromarray(img_rgb)).unsqueeze(0).to(DEVICE)

                with torch.no_grad():
                    outputs = model(img_tensor)
                    raw_20 = max(0, outputs[0].item() * STATS["pm20"]["std"] + STATS["pm20"]["mean"])
                    raw_25 = max(0, outputs[1].item() * STATS["pm2.5"]["std"] + STATS["pm2.5"]["mean"])
                    raw_10 = max(0, outputs[2].item() * STATS["pm10"]["std"] + STATS["pm10"]["mean"])

                    if frame_count == 0:
                        preds["pm20"], preds["pm2.5"], preds["pm10"] = raw_20, raw_25, raw_10
                    else:
                        preds["pm20"] = 0.7 * raw_20 + 0.3 * preds["pm20"]
                        preds["pm2.5"] = 0.7 * raw_25 + 0.3 * preds["pm2.5"]
                        preds["pm10"] = 0.7 * raw_10 + 0.3 * preds["pm10"]

            # 绘制 UI
            overlay = frame.copy()
            cv2.rectangle(overlay, (width - 340, 20), (width - 20, 190), (40, 40, 40), -1)
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
            font = cv2.FONT_HERSHEY_DUPLEX
            cv2.putText(frame, f"PM20 : {preds['pm20']:>5.1f}", (width - 320, 65), font, 1.0, (200, 200, 200), 2)
            cv2.putText(frame, f"PM2.5: {preds['pm2.5']:>5.1f}", (width - 320, 115), font, 1.0, (0, 255, 255), 2)
            cv2.putText(frame, f"PM10 : {preds['pm10']:>5.1f}", (width - 320, 165), font, 1.0, (0, 165, 255), 2)
            cv2.putText(frame, current_dt.strftime("%Y-%m-%d %H:%M:%S"), (30, height - 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 0), 2)

            out.write(frame)
            frame_count += 1
            pbar.update(1)

    cap.release()
    out.release()


# --- 4. 批量处理逻辑 ---
def main():
    print(f"[INFO] 正在初始化模型...")
    model = load_model()

    # 获取所有视频文件
    video_extensions = ('.mp4', '.avi', '.mkv', '.mov')
    video_files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(video_extensions)]

    if not video_files:
        print(f"[WARN] 在路径 {INPUT_DIR} 下没有找到视频文件。")
        return

    print(f"[INFO] 找到 {len(video_files)} 个视频待处理。")

    for filename in video_files:
        video_path = os.path.join(INPUT_DIR, filename)
        output_name = os.path.splitext(filename)[0] + "_predicted.mp4"
        output_path = os.path.join(OUTPUT_DIR, output_name)

        print(f"\n>>> 开始处理: {filename}")
        process_single_video(model, video_path, output_path)
        print(f">>> 已保存至: {output_path}")

    print("\n" + "=" * 40)
    print(f"批量任务完成！总计: {len(video_files)} 个视频。")
    print(f"结果文件夹: {OUTPUT_DIR}")
    print("=" * 40)


if __name__ == "__main__":
    main()