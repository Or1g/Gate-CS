# import os
# import subprocess
#
# # --- 配置路径 ---
# WEB_VIDEO_DIR = r"F:\PM2.5_monitor\code\AQICNNLSTM-main\dataall\web_monitor\videos"
#
#
# def convert_to_h264():
#     # 获取目录下所有视频
#     videos = [f for f in os.listdir(WEB_VIDEO_DIR) if f.endswith(".mp4")]
#
#     if not videos:
#         print("未发现视频文件，请检查路径。")
#         return
#
#     print(f"开始转码 {len(videos)} 个视频以适配浏览器...")
#
#     for v in videos:
#         input_path = os.path.join(WEB_VIDEO_DIR, v)
#         # 临时输出文件
#         output_path = os.path.join(WEB_VIDEO_DIR, "fixed_" + v)
#
#         # FFmpeg 命令参数说明：
#         # -vcodec libx264: 强制使用 H.264 编码
#         # -pix_fmt yuv420p: 网页兼容的最标准像素格式
#         # -movflags +faststart: 优化网页加载速度，允许边下边播
#         cmd = [
#             "ffmpeg", "-i", input_path,
#             "-vcodec", "libx264",
#             "-pix_fmt", "yuv420p",
#             "-movflags", "+faststart",
#             output_path, "-y"
#         ]
#
#         try:
#             print(f"正在转码: {v} ...")
#             # 运行转码命令
#             subprocess.run(cmd, check=True)
#
#             # 转码成功后，删除旧视频，将新视频改名回原名
#             os.remove(input_path)
#             os.rename(output_path, input_path)
#             print(f"✓ {v} 修复成功")
#         except Exception as e:
#             print(f"✗ {v} 修复失败，请确保电脑已安装 FFmpeg。错误: {e}")
#
#
# if __name__ == "__main__":
#     convert_to_h264()
#
# #
# # import os
# # from datetime import datetime
# #
# # # 指向你已经存有 6 个视频的目录
# # WEB_ROOT = r"F:\PM2.5_monitor\code\AQICNNLSTM-main\dataall\web_monitor\new"
# # WEB_VIDEO_DIR = os.path.join(WEB_ROOT, "videos")
# #
# #
# # def fix_web_display():
# #     # 1. 扫描目录下已有的预测视频
# #     video_files = [f for f in os.listdir(WEB_VIDEO_DIR) if f.lower().endswith('_predicted.mp4')]
# #
# #     if not video_files:
# #         print(f"[错误] 在 {WEB_VIDEO_DIR} 下没找到任何以 _predicted.mp4 结尾的文件！")
# #         return
# #
# #     print(f"[INFO] 找到 {len(video_files)} 个视频，正在生成网页卡片...")
# #
# #     # 2. 构建卡片 HTML
# #     items_html = ""
# #     for v in video_files:
# #         station_name = v.split('_')[0]
# #         items_html += f'''
# #         <div class="card" onclick="openModal('videos/{v}')">
# #             <div class="video-container">
# #                 <video muted loop onmouseover="this.play()" onmouseout="this.pause()">
# #                     <source src="videos/{v}" type="video/mp4">
# #                 </video>
# #             </div>
# #             <div class="info">
# #                 <h3>{station_name} 监测站</h3>
# #                 <p>状态: 已预测 | 时间: {datetime.now().strftime('%Y-%m-%d')}</p>
# #             </div>
# #         </div>'''
# #
# #     # 3. 完整的 HTML 模板 (带点击放大功能)
# #     html_template = f'''
# # <!DOCTYPE html>
# # <html>
# # <head>
# #     <meta charset="UTF-8"><title>Gate-CS 颗粒物监测系统</title>
# #     <style>
# #         body {{ background: #0a0a0b; color: #fff; font-family: 'Segoe UI', sans-serif; margin: 0; padding: 40px; }}
# #         h1 {{ text-align: center; color: #00e5ff; text-transform: uppercase; letter-spacing: 3px; }}
# #         .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(350px, 1fr)); gap: 30px; margin-top: 40px; }}
# #         .card {{ background: #16161a; border-radius: 15px; overflow: hidden; cursor: pointer; transition: 0.3s; border: 1px solid #2d2d35; }}
# #         .card:hover {{ transform: translateY(-10px); border-color: #00e5ff; box-shadow: 0 10px 30px rgba(0,229,255,0.2); }}
# #         .video-container {{ width: 100%; aspect-ratio: 16/9; background: #000; }}
# #         video {{ width: 100%; height: 100%; object-fit: cover; }}
# #         .info {{ padding: 20px; }}
# #         .modal {{ display: none; position: fixed; z-index: 100; left:0; top:0; width:100%; height:100%; background: rgba(0,0,0,0.9); }}
# #         .modal-content {{ position: absolute; top:50%; left:50%; transform: translate(-50%, -50%); width: 80%; }}
# #         .modal-content video {{ width: 100%; border: 2px solid #00e5ff; }}
# #         .close {{ position: absolute; top: 30px; right: 40px; color: #fff; font-size: 50px; cursor: pointer; }}
# #     </style>
# # </head>
# # <body>
# #     <h1>Gate-CS Multi-Modal Air Quality Monitor</h1>
# #     <div class="grid">{items_html}</div>
# #     <div id="modal" class="modal" onclick="closeModal()">
# #         <span class="close">&times;</span>
# #         <div class="modal-content" onclick="event.stopPropagation()">
# #             <video id="v" controls autoplay></video>
# #         </div>
# #     </div>
# #     <script>
# #         function openModal(s) {{
# #             document.getElementById('modal').style.display='block';
# #             const v = document.getElementById('v');
# #             v.src = s;
# #         }}
# #         function closeModal() {{
# #             document.getElementById('modal').style.display='none';
# #             document.getElementById('v').pause();
# #         }}
# #     </script>
# # </body>
# # </html>'''
# #
# #     with open(os.path.join(WEB_ROOT, "index.html"), "wb") as f:
# #         f.write(html_template.encode('utf-8'))
# #
# #     print(f"[SUCCESS] index.html 已重新生成。请刷新浏览器访问 http://localhost:8000")
# #
# #
# # if __name__ == "__main__":
# #     fix_web_display()


from moviepy.editor import VideoFileClip
import os

# --- 配置区域 ---
video_path = r"F:\PM2.5_monitor\code\AQICNNLSTM-main\dataall\web_monitor\videos\record.mp4"
output_path = os.path.splitext(video_path)[0] + ".gif"


def convert_to_gif(input_v, output_g):
    print(f"正在处理: {input_v}")

    # 加载视频
    clip = VideoFileClip(input_v)

    # 优化建议：
    # 1. resize: 缩小尺寸（如宽度 480px），能显著减小体积
    # 2. fps: 降低帧率（通常 10-15 即可），GIF 帧率太高体积会爆炸
    final_clip = clip.resize(width=480).set_fps(12)

    # 写入文件
    final_clip.write_gif(output_g, program='ffmpeg', opt='nq')

    print(f"✅ 转换成功！保存位置: {output_g}")
    clip.close()


if __name__ == "__main__":
    if os.path.exists(video_path):
        convert_to_gif(video_path, output_path)
    else:
        print("错误：找不到指定的视频文件。")