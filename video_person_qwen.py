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

CONFIG = {
    "video_source": "video/input/person.mp4",
    "output_path": "video/output/tracked_persons_output.mp4",
    "api_key": "sk-317747cf8e8047f3bc52a94c4f382f22",
    "model": "qwen2.5-vl-72b-instruct",
    "api_timeout": 120,
    "detection_interval": 100,  # 每15帧检测一次，可以调整
    "max_age": 30,
    "conf_threshold": 0.3,  # 降低置信度阈值，因为人物较小
    "show_video": True,
    "save_video": True,
    "max_image_size": 640,
}


class QwenAPIPersonDetector:
    def __init__(self, api_key, model="qwen2.5-vl-72b-instruct"):
        self.api_key = api_key
        self.base_url = "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
        self.model = model
        self.scale_factor = 1.0

        # 无人机视角人物检测提示词
        self.detection_prompt = """这是一张无人机航拍视频帧，请检测图像中的所有人物。
由于是航拍视角，人物可能会显得很小，请仔细观察：
1. 注意人的形状特征：头部、身体轮廓
2. 区分人物和其他小物体（如车辆、动物、垃圾桶等）
3. 即使人物很小也要标注出来
4. 注意运动中的人物

请按以下JSON格式返回结果：
{
    "persons": [
        {
            "id": 1,
            "bbox": [x1, y1, x2, y2],
            "confidence": 0.85,
            "type": "person"
        }
    ]
}

其中bbox格式为[左上角x, 左上角y, 右下角x, 右下角y]，坐标为像素值。"""

    def frame_to_base64(self, frame):
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        original_height, original_width = frame_rgb.shape[:2]

        max_size = CONFIG.get("max_image_size", 640)
        scale = min(max_size / original_width, max_size / original_height)

        if scale < 1.0:
            new_width = int(original_width * scale)
            new_height = int(original_height * scale)
            pil_image = Image.fromarray(frame_rgb).resize((new_width, new_height), Image.LANCZOS)
            self.scale_factor = scale
        else:
            pil_image = Image.fromarray(frame_rgb)
            self.scale_factor = 1.0

        buffered = BytesIO()
        pil_image.save(buffered, format="JPEG", quality=85)
        img_str = base64.b64encode(buffered.getvalue()).decode()
        return img_str

    def detect_persons_api(self, frame):
        try:
            original_height, original_width = frame.shape[:2]

            image_base64 = self.frame_to_base64(frame)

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

            response = requests.post(self.base_url, headers=headers, json=data, timeout=CONFIG.get("api_timeout", 120))

            if response.status_code == 200:
                result = response.json()
                output_text = result.get('output', {}).get('choices', [{}])[0].get('message', {}).get('content', '')

                if isinstance(output_text, list) and len(output_text) > 0:
                    output_text = output_text[0].get('text', '')

                print(f"API返回: {output_text[:200]}...")
                return self.parse_detection_result(output_text)
            else:
                print(f"API请求失败: {response.status_code}, {response.text}")
                return []

        except Exception as e:
            print(f"Qwen API检测错误: {e}")
            return []

    def parse_detection_result(self, response_text):
        detections = []

        try:
            print(f"解析的文本类型: {type(response_text)}")
            print(f"解析的文本内容: {response_text[:500]}...")

            if not isinstance(response_text, str):
                print(f"响应不是字符串类型: {type(response_text)}")
                return []

            json_pattern = r'```json\s*(.*?)\s*```'
            json_match = re.search(json_pattern, response_text, re.DOTALL)
            if json_match:
                json_str = json_match.group(1).strip()
                print(f"提取的JSON: {json_str[:300]}...")

                if json_str.count('{') != json_str.count('}'):
                    print("JSON不完整，尝试修复...")
                    missing_braces = json_str.count('{') - json_str.count('}')
                    if missing_braces > 0:
                        json_str += '}' * missing_braces

                result = json.loads(json_str)

                # 支持 persons 和 people 字段
                persons_key = 'persons' if 'persons' in result else 'people'

                if persons_key in result:
                    for person in result[persons_key]:
                        if 'bbox' in person and len(person['bbox']) == 4:
                            x1, y1, x2, y2 = person['bbox']

                            if x1 >= 0 and y1 >= 0 and x2 > x1 and y2 > y1:
                                conf = person.get('confidence', 0.8)
                                # 过滤低置信度检测
                                if conf >= CONFIG.get('conf_threshold', 0.3):
                                    detections.append([float(x1), float(y1), float(x2), float(y2), float(conf),
                                                       1])  # class_id = 1 for person
                                    print(f"检测到人物: [{x1}, {y1}, {x2}, {y2}], 置信度: {conf}")
                                else:
                                    print(f"置信度过低，跳过: [{x1}, {y1}, {x2}, {y2}], 置信度: {conf}")
                            else:
                                print(f"无效的边界框: [{x1}, {y1}, {x2}, {y2}]")

            # 如果上面没有找到，尝试直接提取JSON
            if not detections:
                json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
                if json_match:
                    json_str = json_match.group()

                    if json_str.count('{') != json_str.count('}'):
                        print("JSON不完整，跳过...")
                        return []

                    result = json.loads(json_str)

                    persons_key = 'persons' if 'persons' in result else 'people'
                    if persons_key in result:
                        for person in result[persons_key]:
                            if 'bbox' in person and len(person['bbox']) == 4:
                                x1, y1, x2, y2 = person['bbox']

                                if x1 >= 0 and y1 >= 0 and x2 > x1 and y2 > y1:
                                    conf = person.get('confidence', 0.8)
                                    if conf >= CONFIG.get('conf_threshold', 0.3):
                                        detections.append([float(x1), float(y1), float(x2), float(y2), float(conf), 1])

            # 最后的正则表达式备选方案
            if not detections:
                print("JSON解析失败，尝试正则表达式...")
                coord_pattern = r'\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]'
                coords = re.findall(coord_pattern, response_text)
                for coord in coords:
                    x1, y1, x2, y2 = map(int, coord)
                    if x1 >= 0 and y1 >= 0 and x2 > x1 and y2 > y1:
                        detections.append([float(x1), float(y1), float(x2), float(y2), 0.6, 1])

        except json.JSONDecodeError as e:
            print(f"JSON解析错误: {e}")
            # 可能是API返回被截断，尝试使用正则表达式...
            print("可能是API返回被截断，尝试使用正则表达式...")
            try:
                coord_pattern = r'"bbox":\s*\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]'
                coords = re.findall(coord_pattern, response_text)
                for coord in coords:
                    x1, y1, x2, y2 = map(int, coord)
                    if x1 >= 0 and y1 >= 0 and x2 > x1 and y2 > y1:
                        detections.append([float(x1), float(y1), float(x2), float(y2), 0.6, 1])
            except Exception as e2:
                print(f"正则表达式解析也失败: {e2}")

        except Exception as e:
            print(f"解析检测结果错误: {e}")
            import traceback
            traceback.print_exc()

        # 修复：坐标缩放应该在所有处理完成后进行
        if self.scale_factor != 1.0:
            print(f"坐标缩放因子: {self.scale_factor}")
            for det in detections:
                det[0] /= self.scale_factor  # x1
                det[1] /= self.scale_factor  # y1
                det[2] /= self.scale_factor  # x2
                det[3] /= self.scale_factor  # y2

        print(f"最终检测结果: {len(detections)} 个人物")
        return detections


class QwenAPIDeepSortPersonTracker:
    def __init__(self, config):
        self.detector = QwenAPIPersonDetector(config["api_key"], config["model"])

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

        # 为人物跟踪使用更鲜艳的颜色
        self.colors = [
            (0, 255, 0),  # 绿色
            (255, 0, 0),  # 蓝色
            (0, 0, 255),  # 红色
            (255, 255, 0),  # 青色
            (255, 0, 255),  # 洋红
            (0, 255, 255),  # 黄色
            (128, 255, 0),  # 春绿色
            (255, 128, 0),  # 橙色
            (128, 0, 255),  # 紫色
            (255, 255, 128),  # 浅黄色
        ]

    def get_detections(self, frame):
        self.frame_count += 1

        if self.frame_count % self.detection_interval == 1:
            print(f"第 {self.frame_count} 帧: 调用Qwen API进行人物检测...")
            detections = self.detector.detect_persons_api(frame)
            self.last_detections = detections
            print(f"检测到 {len(detections)} 个人物")
        else:
            detections = self.last_detections

        return detections

    def track_objects(self, frame, detections):
        if len(detections) > 0:
            formatted_detections = []
            frame_height, frame_width = frame.shape[:2]

            for det in detections:
                x1, y1, x2, y2, conf, class_id = det

                # 确保坐标在有效范围内
                x1 = max(0, min(x1, frame_width - 1))
                y1 = max(0, min(y1, frame_height - 1))
                x2 = max(x1 + 1, min(x2, frame_width))
                y2 = max(y1 + 1, min(y2, frame_height))

                w = x2 - x1
                h = y2 - y1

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
        for track in tracks:
            if not track.is_confirmed():
                continue

            track_id = track.track_id
            ltrb = track.to_ltrb()

            x1, y1, x2, y2 = int(ltrb[0]), int(ltrb[1]), int(ltrb[2]), int(ltrb[3])

            # 确保track_id是有效的整数
            try:
                track_id = int(track_id)
            except (ValueError, TypeError):
                track_id = 0

            track_id = abs(track_id)

            # 使用预定义的颜色
            color = self.colors[track_id % len(self.colors)]

            # 绘制边界框
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # 绘制标签
            label = 'Person'

            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(frame, (x1, y1 - label_size[1] - 8),
                          (x1 + label_size[0], y1), color, -1)
            cv2.putText(frame, label, (x1, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return frame

    def process_video(self, config):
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

        # 获取视频属性
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # 确保输出目录存在
        if output_path:
            output_dir = Path(output_path).parent
            output_dir.mkdir(parents=True, exist_ok=True)

            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        print(f"开始处理无人机视频...")
        print(f"视频文件: {video_source}")
        print(f"分辨率: {width}x{height}, FPS: {fps}, 总帧数: {total_frames}")
        print(f"检测间隔: 每 {self.detection_interval} 帧调用一次Qwen API")
        print(f"置信度阈值: {config['conf_threshold']}")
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

                # 跟踪对象
                tracks = self.track_objects(frame, detections)

                # 绘制跟踪结果
                frame = self.draw_tracks(frame, tracks)

                # 添加信息显示
                cv2.putText(frame, f'Frame: {self.frame_count}/{total_frames}', (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(frame, f'Persons: {len([t for t in tracks if t.is_confirmed()])}',
                            (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                # 标记API检测帧
                if self.frame_count % self.detection_interval == 1:
                    cv2.putText(frame, 'Qwen API Detection', (10, 110),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                # 添加无人机视角标识
                cv2.putText(frame, 'Drone View Person Tracking', (10, height - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

                # 显示视频
                if show_video:
                    try:
                        cv2.imshow('Drone Person Tracking - Qwen API + DeepSORT', frame)
                        if cv2.waitKey(1) & 0xFF == ord('q'):
                            break
                    except cv2.error:
                        print("警告: OpenCV没有GUI支持，无法显示视频窗口")
                        show_video = False

                # 写入输出视频
                if output_path:
                    out.write(frame)

                # 进度显示
                if self.frame_count % 10 == 0:
                    print(
                        f"已处理 {self.frame_count}/{total_frames} 帧... (进度: {self.frame_count / total_frames * 100:.1f}%)")

        except KeyboardInterrupt:
            print("用户中断处理...")

        finally:
            # 清理资源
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

    print("=" * 60)
    print("无人机视角人物检测跟踪系统 (Qwen API + DeepSORT)")
    print("=" * 60)

    print(f"视频源: {CONFIG['video_source']}")
    print(f"输出路径: {CONFIG['output_path']}")
    print(f"检测间隔: 每{CONFIG['detection_interval']}帧")
    print(f"置信度阈值: {CONFIG['conf_threshold']}")
    print(f"使用模型: {CONFIG['model']}")
    print("=" * 60)

    # 创建跟踪器
    tracker = QwenAPIDeepSortPersonTracker(CONFIG)

    # 处理视频
    tracker.process_video(CONFIG)


if __name__ == '__main__':
    main()