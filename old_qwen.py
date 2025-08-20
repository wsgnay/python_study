import cv2
import numpy as np
import requests
import base64
import json
import re
from io import BytesIO
from PIL import Image
from deep_sort_realtime.deepsort_tracker import DeepSort
from pathlib import Path

# ==================== 配置区域 ====================
# 在这里修改你的配置
CONFIG = {
    # 视频路径设置
    "video_source": "5.mp4",  # 视频文件路径，或者用 0 表示摄像头
    "output_path": "tracked_cars_output.mp4",  # 输出视频路径

    # API设置
    "api_key": "sk-317747cf8e8047f3bc52a94c4f382f22",  # 你的API密钥
    "model": "qwen2.5-vl-7b-instruct",  # 模型选择: qwen2-vl-7b-instruct 或 qwen2-vl-72b-instruct
    "api_timeout": 120,  # API超时时间(秒)，增加以避免大模型响应被截断

    # 跟踪参数
    "detection_interval": 15,  # 每几帧调用一次API（建议5-10）
    "max_age": 30,  # 跟踪目标最大丢失帧数
    "conf_threshold": 0.5,  # 置信度阈值

    # 显示设置
    "show_video": True,  # 是否显示实时视频窗口（True/False）
    "save_video": True,  # 是否保存输出视频（True/False）
}


# ==================== 配置区域结束 ====================


class QwenAPIDetector:
    def __init__(self, api_key, model="qwen2-vl-7b-instruct"):
        """
        初始化Qwen API检测器
        """
        self.api_key = api_key
        self.base_url = "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
        self.model = model

        # 检测提示词
        self.detection_prompt = """请检测图像中的所有汽车（包括轿车、SUV、卡车、货车等所有类型的车辆）。
对于每辆车，请返回其边界框坐标。

请按以下JSON格式返回结果：
{
    "cars": [
        {
            "id": 1,
            "bbox": [x1, y1, x2, y2],
            "confidence": 0.95,
            "type": "car"
        }
    ]
}

其中bbox格式为[左上角x, 左上角y, 右下角x, 右下角y]，坐标为像素值。"""

    def frame_to_base64(self, frame):
        """将OpenCV帧转换为base64编码"""
        # 转换BGR到RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # 转换为PIL Image
        pil_image = Image.fromarray(frame_rgb)
        # 转换为base64
        buffered = BytesIO()
        pil_image.save(buffered, format="JPEG", quality=85)
        img_str = base64.b64encode(buffered.getvalue()).decode()
        return img_str

    def detect_cars_api(self, frame):
        """
        使用Qwen API检测汽车
        """
        try:
            # 将帧转换为base64
            image_base64 = self.frame_to_base64(frame)

            # 构建API请求
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }

            data = {
                "model": self.model,
                "input": {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "image": f"data:image/jpeg;base64,{image_base64}"
                                },
                                {
                                    "text": self.detection_prompt
                                }
                            ]
                        }
                    ]
                },
                "parameters": {
                    "result_format": "message"
                }
            }

            # 发送请求
            response = requests.post(self.base_url, headers=headers, json=data, timeout=CONFIG.get("api_timeout", 120))

            if response.status_code == 200:
                result = response.json()
                # 修复：正确提取API返回内容
                output_text = result.get('output', {}).get('choices', [{}])[0].get('message', {}).get('content', '')

                # 如果content是列表，提取文本
                if isinstance(output_text, list) and len(output_text) > 0:
                    output_text = output_text[0].get('text', '')

                print(f"API返回: {output_text[:200]}...")  # 显示前200个字符
                return self.parse_detection_result(output_text)
            else:
                print(f"API请求失败: {response.status_code}, {response.text}")
                return []

        except Exception as e:
            print(f"Qwen API检测错误: {e}")
            return []

    def parse_detection_result(self, response_text):
        """解析检测结果"""
        detections = []

        try:
            print(f"解析的文本类型: {type(response_text)}")
            print(f"解析的文本内容: {response_text[:500]}...")

            # 确保response_text是字符串
            if not isinstance(response_text, str):
                print(f"响应不是字符串类型: {type(response_text)}")
                return []

            # 尝试提取JSON - 先找到```json和```之间的内容
            json_pattern = r'```json\s*(.*?)\s*```'
            json_match = re.search(json_pattern, response_text, re.DOTALL)

            if json_match:
                json_str = json_match.group(1).strip()
                print(f"提取的JSON: {json_str[:300]}...")

                # 检查JSON是否完整
                if json_str.count('{') != json_str.count('}'):
                    print("JSON不完整，尝试修复...")
                    # 尝试添加缺失的大括号
                    missing_braces = json_str.count('{') - json_str.count('}')
                    if missing_braces > 0:
                        json_str += '}' * missing_braces

                result = json.loads(json_str)

                if 'cars' in result:
                    for car in result['cars']:
                        if 'bbox' in car and len(car['bbox']) == 4:
                            x1, y1, x2, y2 = car['bbox']

                            # 验证边界框的有效性
                            if x1 >= 0 and y1 >= 0 and x2 > x1 and y2 > y1:
                                conf = car.get('confidence', 0.8)
                                detections.append([float(x1), float(y1), float(x2), float(y2), float(conf), 2])
                                print(f"检测到车辆: [{x1}, {y1}, {x2}, {y2}], 置信度: {conf}")
                            else:
                                print(f"无效的边界框: [{x1}, {y1}, {x2}, {y2}]")

            # 如果没有找到```json格式，尝试直接找JSON
            if not detections:
                json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
                if json_match:
                    json_str = json_match.group()

                    # 检查JSON是否完整
                    if json_str.count('{') != json_str.count('}'):
                        print("JSON不完整，跳过...")
                        return []

                    result = json.loads(json_str)

                    if 'cars' in result:
                        for car in result['cars']:
                            if 'bbox' in car and len(car['bbox']) == 4:
                                x1, y1, x2, y2 = car['bbox']

                                # 验证边界框的有效性
                                if x1 >= 0 and y1 >= 0 and x2 > x1 and y2 > y1:
                                    conf = car.get('confidence', 0.8)
                                    detections.append([float(x1), float(y1), float(x2), float(y2), float(conf), 2])

            # 如果JSON解析失败，尝试正则表达式
            if not detections:
                print("JSON解析失败，尝试正则表达式...")
                coord_pattern = r'\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]'
                coords = re.findall(coord_pattern, response_text)
                for coord in coords:
                    x1, y1, x2, y2 = map(int, coord)
                    if x1 >= 0 and y1 >= 0 and x2 > x1 and y2 > y1:
                        detections.append([float(x1), float(y1), float(x2), float(y2), 0.8, 2])

        except json.JSONDecodeError as e:
            print(f"JSON解析错误: {e}")
            print("可能是API返回被截断，尝试使用正则表达式...")
            # 使用正则表达式作为备用方案
            try:
                coord_pattern = r'"bbox":\s*\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]'
                coords = re.findall(coord_pattern, response_text)
                for coord in coords:
                    x1, y1, x2, y2 = map(int, coord)
                    if x1 >= 0 and y1 >= 0 and x2 > x1 and y2 > y1:
                        detections.append([float(x1), float(y1), float(x2), float(y2), 0.8, 2])
            except Exception as e2:
                print(f"正则表达式解析也失败: {e2}")
        except Exception as e:
            print(f"解析检测结果错误: {e}")
            import traceback
            traceback.print_exc()

        print(f"最终检测结果: {len(detections)} 辆车")
        return detections


class QwenAPIDeepSortTracker:
    def __init__(self, config):
        """
        初始化Qwen API + DeepSORT跟踪器
        """
        # 初始化Qwen API检测器
        self.detector = QwenAPIDetector(config["api_key"], config["model"])

        # 初始化DeepSORT
        self.deep_sort = DeepSort(
            max_age=config["max_age"],
            n_init=3,
            max_iou_distance=0.7,
            max_cosine_distance=0.2,
            nn_budget=100
        )

        self.detection_interval = config["detection_interval"]
        self.frame_count = 0
        self.last_detections = []

        # 颜色调色板
        self.colors = np.random.randint(0, 255, size=(100, 3), dtype=np.uint8)

    def get_detections(self, frame):
        """获取当前帧的检测结果"""
        self.frame_count += 1

        # 根据间隔决定是否调用API
        if self.frame_count % self.detection_interval == 1:
            print(f"第 {self.frame_count} 帧: 调用Qwen API进行检测...")
            detections = self.detector.detect_cars_api(frame)
            self.last_detections = detections
            print(f"检测到 {len(detections)} 辆汽车")
        else:
            # 使用上一次的检测结果
            detections = self.last_detections

        return detections

    def track_objects(self, frame, detections):
        """使用DeepSORT跟踪目标"""
        if len(detections) > 0:
            formatted_detections = []
            frame_height, frame_width = frame.shape[:2]

            for det in detections:
                x1, y1, x2, y2, conf, class_id = det

                # 确保边界框在图像范围内
                x1 = max(0, min(x1, frame_width - 1))
                y1 = max(0, min(y1, frame_height - 1))
                x2 = max(x1 + 1, min(x2, frame_width))
                y2 = max(y1 + 1, min(y2, frame_height))

                w = x2 - x1
                h = y2 - y1

                # 确保宽度和高度大于0
                if w > 0 and h > 0:
                    formatted_detections.append([
                        [float(x1), float(y1), float(w), float(h)],
                        float(conf),
                        int(class_id)
                    ])
                else:
                    print(f"跳过无效检测: [{x1}, {y1}, {x2}, {y2}] -> w={w}, h={h}")

            try:
                tracks = self.deep_sort.update_tracks(formatted_detections, frame=frame)
            except Exception as e:
                print(f"DeepSORT跟踪错误: {e}")
                tracks = []
        else:
            try:
                tracks = self.deep_sort.update_tracks([], frame=frame)
            except Exception as e:
                print(f"DeepSORT更新错误: {e}")
                tracks = []

        return tracks

    def draw_tracks(self, frame, tracks):
        """绘制跟踪结果"""
        for track in tracks:
            if not track.is_confirmed():
                continue

            track_id = track.track_id
            ltrb = track.to_ltrb()

            x1, y1, x2, y2 = int(ltrb[0]), int(ltrb[1]), int(ltrb[2]), int(ltrb[3])

            # 处理track_id类型
            try:
                track_id = int(track_id)
            except (ValueError, TypeError):
                track_id = 0

            track_id = abs(track_id)

            # 选择颜色
            color = self.colors[track_id % 100].tolist()

            # 绘制边界框
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # 绘制标签
            label = f'Car#{track_id}'

            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(frame, (x1, y1 - label_size[1] - 10),
                          (x1 + label_size[0], y1), color, -1)
            cv2.putText(frame, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return frame

    def process_video(self, config):
        """处理视频"""
        video_source = config["video_source"]
        output_path = config["output_path"] if config["save_video"] else None
        show_video = config["show_video"]

        # 打开视频源
        if isinstance(video_source, int):
            cap = cv2.VideoCapture(video_source)
        else:
            cap = cv2.VideoCapture(str(video_source))

        if not cap.isOpened():
            print(f"错误: 无法打开视频源 {video_source}")
            return

        # 获取视频信息
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # 设置输出视频
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        print(f"开始处理视频...")
        print(f"视频文件: {video_source}")
        print(f"分辨率: {width}x{height}, FPS: {fps}, 总帧数: {total_frames}")
        print(f"检测间隔: 每 {self.detection_interval} 帧调用一次Qwen API")
        print(f"使用模型: {config['model']}")
        if output_path:
            print(f"输出文件: {output_path}")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # 获取检测结果
                detections = self.get_detections(frame)

                # 跟踪目标
                tracks = self.track_objects(frame, detections)

                # 绘制跟踪结果
                frame = self.draw_tracks(frame, tracks)

                # 添加帧信息
                cv2.putText(frame, f'Frame: {self.frame_count}/{total_frames}', (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(frame, f'Cars: {len([t for t in tracks if t.is_confirmed()])}',
                            (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                # 显示是否调用了API
                if self.frame_count % self.detection_interval == 1:
                    cv2.putText(frame, 'Qwen API Detection', (10, 110),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                # 显示视频
                if show_video:
                    try:
                        cv2.imshow('Qwen API + DeepSORT Tracking', frame)
                        if cv2.waitKey(1) & 0xFF == ord('q'):
                            break
                    except cv2.error:
                        print("警告: OpenCV没有GUI支持，无法显示视频窗口")
                        show_video = False

                # 保存视频
                if output_path:
                    out.write(frame)

                if self.frame_count % 10 == 0:
                    print(
                        f"已处理 {self.frame_count}/{total_frames} 帧... (进度: {self.frame_count / total_frames * 100:.1f}%)")

        except KeyboardInterrupt:
            print("用户中断处理...")

        finally:
            # 释放资源
            cap.release()
            if output_path:
                out.release()
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass

            print(f"处理完成! 总共处理了 {self.frame_count} 帧")
            if output_path:
                print(f"输出视频已保存: {output_path}")


def main():
    # 检查视频文件是否存在
    if not isinstance(CONFIG["video_source"], int) and not Path(CONFIG["video_source"]).exists():
        print(f"错误: 视频文件不存在 {CONFIG['video_source']}")
        print("请在代码顶部的CONFIG中修改video_source路径")
        return

    print("=" * 50)
    print("Qwen API + DeepSORT 汽车跟踪系统")
    print("=" * 50)

    # 显示配置信息
    print(f"视频源: {CONFIG['video_source']}")
    print(f"输出路径: {CONFIG['output_path']}")
    print(f"检测间隔: 每{CONFIG['detection_interval']}帧")
    print(f"使用模型: {CONFIG['model']}")
    print("=" * 50)

    # 创建跟踪器
    tracker = QwenAPIDeepSortTracker(CONFIG)

    # 处理视频
    tracker.process_video(CONFIG)


if __name__ == '__main__':
    main()