import cv2
import numpy as np


def remove_high_saturation_regions(image_path, output_path, threshold=170):
    """
    消除图像中颜色深度（饱和度）大于指定阈值的区域，并用白色替代。

    Args:
        image_path: 输入图片路径
        output_path: 输出图片保存路径
        threshold: 颜色深度阈值 (0-255), 默认为90
    """
    # 1. 读取图像
    # 注意：OpenCV读取的格式是 BGR
    img = cv2.imread(image_path)
    if img is None:
        print(f"无法读取路径: {image_path}")
        return

    # 2. 将图像转换为 HSV 颜色空间
    # H: 色调, S: 饱和度(即颜色深度), V: 明度
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # 3. 提取饱和度通道 (S channel)
    # OpenCV中 S 的范围是 0-255
    saturation = hsv[:, :, 1]

    # 4. 创建掩码：找到饱和度 > threshold 的区域
    # 这里对应您要求的 "颜色深度大于90"
    mask = saturation > threshold

    # 5. 将原图中对应掩码的区域替换为白色
    # 白色在 BGR 空间中是 [255, 255, 255]
    img[mask] = [255, 255, 255]

    # 6. 保存结果
    cv2.imwrite(output_path, img)
    print(f"处理完成。已将饱和度 > {threshold} 的区域替换为白色。")
    print(f"结果已保存至: {output_path}")


# --- 使用示例 ---
if __name__ == "__main__":
    # 请替换为您实际的图片路径 (例如截取的中间那张 PM10 LRP 图)
    input_img = "F:\PM2.5_monitor\code\AQICNNLSTM-main\dataall\maskedimage\ScreenShot_2025-12-17_105149_691.png"
    output_img = "F:\PM2.5_monitor\code\AQICNNLSTM-main\dataall\maskedimage\pm10_lrp_filtered.png"

    # 执行处理
    # 如果您没有准备好的图片，请先将您问题中的中间那张图截图保存为 pm10_lrp.png
    try:
        remove_high_saturation_regions(input_img, output_img, threshold=170)
    except Exception as e:
        print(f"发生错误 (请确保已安装 opencv-python): {e}")