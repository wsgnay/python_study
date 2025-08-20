import cv2
import numpy as np
import requests
import base64
import json
import re
from io import BytesIO
from PIL import Image
from pathlib import Path

# 通过 qwen 检测第一帧，后面使用跟踪算法 来对第一帧检测到的目标进行跟踪  强化提示词

CONFIG = {
    "video_source": "video/input/p1.mp4",
    "output_path": "video/output/qwen_k1_output.mp4",
    "api_key": "sk-317747cf8e8047f3bc52a94c4f382f22",
    "model": "qwen2.5-vl-72b-instruct",
    "api_timeout": 120,
    "conf_threshold": 0.3,
    "show_video": True,
    "save_video": True,
    "max_image_size": 640,
    "tracker_type": "MIL",  # 跟踪算法类型: CSRT, KCF, MOSSE等
}

class QwenFirstFrameDetector:
    def __init__(self, api_key, model="qwen2.5-vl-72b-instruct"):
        self.api_key = api_key
        self.base_url = "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
        self.model = model
        self.scale_factor = 1.0

        # 优化后的检测提示词 - 更加详细和精确
        self.detection_prompt = """你正在观看一张无人机航拍视频的第一帧图像。请非常仔细地检测图像中的所有人物。

【重要检测要求】：
1. 仔细观察整个画面：从左到右、从上到下逐一扫描
2. 特别注意画面边缘区域，人物可能刚进入或即将离开画面
3. 检查阴影区域和树木遮挡处，可能有人物隐藏其中
4. 注意水边、建筑物附近、道路上的人物

【人物识别特征】：
- 头部：圆形或椭圆形的深色区域
- 身体：垂直的条状形状，可能有颜色变化（上衣、下装）
- 运动状态：可能在行走、站立、坐着或躺着
- 尺寸：在航拍视角下，人物通常只有几个到几十个像素大小
- 形状：整体呈现人形轮廓，即使很小也要仔细辨认

【避免误判】：
- 不要将以下物体误认为人物：
  - 车辆（汽车、自行车、摩托车）
  - 动物（狗、猫、鸟类）
  - 静物（垃圾桶、路标、石头、树木）
  - 阴影（建筑物、树木的阴影）
  - 地面标记或图案

【检测策略】：
1. 先进行全局扫描，标记所有可能的人形目标
2. 仔细分析每个候选目标的形状和比例
3. 确认是否为真实的人物而非其他物体
4. 宁可多检测也不要遗漏，特别是边缘和遮挡区域

【输出要求】：
- 对于每个检测到的人物，给出精确的边界框坐标
- 置信度应该反映你对该目标确实是人物的确信程度
- 如果不确定但很可能是人物，也要标注出来

请按以下JSON格式返回结果：
{
    "persons": [
        {
            "id": 1,
            "bbox": [x1, y1, x2, y2],
            "confidence": 0.85,
            "type": "person",
            "description": "详细描述该人物的位置和状态"
        }
    ]
}

其中bbox格式为[左上角x, 左上角y, 右下角x, 右下角y]，坐标为像素值。

现在请仔细分析这张航拍图像，确保不遗漏任何人物目标："""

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
            print(f"第一帧已缩放: {original_width}x{original_height} -> {new_width}x{new_height}")
        else:
            pil_image = Image.fromarray(frame_rgb)
            self.scale_factor = 1.0
            print(f"第一帧尺寸: {original_width}x{original_height}")

        buffered = BytesIO()
        pil_image.save(buffered, format="JPEG", quality=90)
        img_str = base64.b64encode(buffered.getvalue()).decode()
        return img_str

    def detect_first_frame(self, frame):
        try:
            print("正在使用优化的Qwen API检测第一帧中的人物...")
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

                print(f"API返回: {output_text[:300]}...")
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
            if not isinstance(response_text, str):
                print(f"响应不是字符串类型: {type(response_text)}")
                return []

            # 尝试提取JSON代码块
            json_pattern = r'```json\s*(.*?)\s*```'
            json_match = re.search(json_pattern, response_text, re.DOTALL)
            if json_match:
                json_str = json_match.group(1).strip()
                print(f"提取的JSON: {json_str[:300]}...")
            else:
                # 如果没有代码块，尝试直接提取JSON
                json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
                if json_match:
                    json_str = json_match.group()
                else:
                    print("未找到有效的JSON格式")
                    return []

            # 解析JSON
            try:
                result = json.loads(json_str)
                persons_key = 'persons' if 'persons' in result else 'people'

                if persons_key in result:
                    for person in result[persons_key]:
                        if 'bbox' in person and len(person['bbox']) == 4:
                            x1, y1, x2, y2 = person['bbox']

                            if x1 >= 0 and y1 >= 0 and x2 > x1 and y2 > y1:
                                conf = person.get('confidence', 0.8)
                                description = person.get('description', 'person')
                                
                                if conf >= CONFIG.get('conf_threshold', 0.3):
                                    detections.append({
                                        'bbox': [float(x1), float(y1), float(x2), float(y2)],
                                        'confidence': float(conf),
                                        'description': description
                                    })
                                    print(f"检测到人物: [{x1}, {y1}, {x2}, {y2}], 置信度: {conf}, 描述: {description}")
                                else:
                                    print(f"置信度过低，跳过: [{x1}, {y1}, {x2}, {y2}], 置信度: {conf}")

            except json.JSONDecodeError as e:
                print(f"JSON解析错误: {e}")
                # 备选正则表达式方案
                coord_pattern = r'\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]'
                coords = re.findall(coord_pattern, response_text)
                for coord in coords:
                    x1, y1, x2, y2 = map(int, coord)
                    if x1 >= 0 and y1 >= 0 and x2 > x1 and y2 > y1:
                        detections.append({
                            'bbox': [float(x1), float(y1), float(x2), float(y2)],
                            'confidence': 0.6,
                            'description': 'person'
                        })

        except Exception as e:
            print(f"解析检测结果错误: {e}")

        # 坐标缩放回原始尺寸
        if self.scale_factor != 1.0:
            print(f"坐标缩放因子: {self.scale_factor}")
            for det in detections:
                det['bbox'][0] /= self.scale_factor
                det['bbox'][1] /= self.scale_factor
                det['bbox'][2] /= self.scale_factor
                det['bbox'][3] /= self.scale_factor

        print(f"最终检测结果: {len(detections)} 个人物")
        return detections


class QwenCVHybridTracker:
    def __init__(self, config):
        self.detector = QwenFirstFrameDetector(config["api_key"], config["model"])
        self.tracker_type = config["tracker_type"]
        self.trackers = []  # 存储多个OpenCV跟踪器
        self.colors = np.random.randint(0, 255, (50, 3))  # 为不同跟踪器分配颜色

        # 可用的跟踪器类型
        self.tracker_types = {
            'BOOSTING': cv2.legacy.TrackerBoosting_create,
            'MIL': cv2.legacy.TrackerMIL_create,
            'KCF': cv2.legacy.TrackerKCF_create,
            'TLD': cv2.legacy.TrackerTLD_create,
            'MEDIANFLOW': cv2.legacy.TrackerMedianFlow_create,
            'MOSSE': cv2.legacy.TrackerMOSSE_create,
            'CSRT': cv2.TrackerCSRT_create,
        }

    def initialize_trackers(self, frame, detections):
        """根据第一帧的检测结果初始化跟踪器"""
        print(f"正在初始化 {len(detections)} 个 {self.tracker_type} 跟踪器...")

        for i, detection in enumerate(detections):
            x1, y1, x2, y2 = detection['bbox']
            # 转换为OpenCV跟踪器需要的格式 (x, y, w, h)
            bbox = (int(x1), int(y1), int(x2 - x1), int(y2 - y1))

            # 创建跟踪器
            if self.tracker_type in self.tracker_types:
                tracker = self.tracker_types[self.tracker_type]()
            else:
                print(f"不支持的跟踪器类型: {self.tracker_type}，使用CSRT")
                tracker = cv2.TrackerCSRT_create()

            # 初始化跟踪器
            success = tracker.init(frame, bbox)

            if success:
                self.trackers.append({
                    'tracker': tracker,
                    'bbox': bbox,
                    'id': i,
                    'active': True,
                    'confidence': detection['confidence'],
                    'description': detection.get('description', 'person'),
                    'color': self.colors[i % 50].tolist(),
                    'lost_frames': 0  # 跟踪失败的连续帧数
                })
                print(f"跟踪器 #{i} 初始化成功，区域: {bbox}, 描述: {detection.get('description', 'person')}")
            else:
                print(f"跟踪器 #{i} 初始化失败")

    def update_trackers(self, frame):
        """更新所有跟踪器"""
        active_trackers = 0

        for tracker_info in self.trackers:
            if tracker_info['active']:
                success, bbox = tracker_info['tracker'].update(frame)

                if success:
                    tracker_info['bbox'] = bbox
                    tracker_info['lost_frames'] = 0
                    active_trackers += 1
                else:
                    tracker_info['lost_frames'] += 1
                    # 如果连续失败超过30帧，标记为无效
                    if tracker_info['lost_frames'] > 30:
                        tracker_info['active'] = False
                        print(f"跟踪器 #{tracker_info['id']} 已失效")

        return active_trackers

    def draw_trackers(self, frame):
        """绘制所有跟踪器的边界框"""
        for tracker_info in self.trackers:
            if tracker_info['active']:
                x, y, w, h = [int(v) for v in tracker_info['bbox']]
                color = tracker_info['color']

                # 根据跟踪状态调整颜色亮度
                if tracker_info['lost_frames'] > 0:
                    # 跟踪不稳定时使用较暗的颜色
                    color = [int(c * 0.6) for c in color]

                # 绘制边界框
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

                # 绘制标签
                label = 'Person'
                confidence = tracker_info['confidence']

                # 显示置信度（来自第一帧检测）
                full_label = f"{label} ({confidence:.2f})"

                label_size = cv2.getTextSize(full_label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                cv2.rectangle(frame, (x, y - label_size[1] - 8),
                              (x + label_size[0], y), color, -1)
                cv2.putText(frame, full_label, (x, y - 4),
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

        print(f"开始处理视频...")
        print(f"视频文件: {video_source}")
        print(f"分辨率: {width}x{height}, FPS: {fps}, 总帧数: {total_frames}")
        print(f"跟踪算法: {self.tracker_type}")
        print(f"置信度阈值: {config['conf_threshold']}")
        print(f"使用优化提示词进行第一帧检测")
        if output_path:
            print(f"输出文件: {output_path}")

        frame_count = 0
        first_frame_processed = False

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1

                if not first_frame_processed:
                    # 处理第一帧：使用优化的Qwen API检测
                    print("=" * 50)
                    print("正在使用优化提示词处理第一帧...")
                    detections = self.detector.detect_first_frame(frame)

                    if detections:
                        # 根据检测结果初始化跟踪器
                        self.initialize_trackers(frame, detections)
                        first_frame_processed = True
                        print(f"第一帧处理完成，共初始化 {len(self.trackers)} 个跟踪器")
                        
                        # 显示检测到的人物信息
                        for i, detection in enumerate(detections):
                            desc = detection.get('description', 'No description')
                            print(f"  人物 #{i+1}: {desc}")
                    else:
                        print("第一帧未检测到任何人物")
                        # 继续处理，但没有跟踪器
                        first_frame_processed = True
                    print("=" * 50)
                else:
                    # 后续帧：使用OpenCV跟踪器更新
                    active_count = self.update_trackers(frame)

                # 绘制跟踪结果
                frame = self.draw_trackers(frame)

                # 添加状态信息
                if first_frame_processed:
                    active_count = len([t for t in self.trackers if t['active']])
                    total_count = len(self.trackers)
                    cv2.putText(frame, f'Tracking: {active_count}/{total_count} persons', (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                else:
                    cv2.putText(frame, 'Processing first frame with Enhanced Qwen API...', (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

                # 显示帧数和方法信息
                cv2.putText(frame, f'Frame: {frame_count}/{total_frames}', (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

                method_text = f'Method: Enhanced Qwen API + {self.tracker_type} Tracking'
                cv2.putText(frame, method_text, (10, height - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

                # 显示视频
                if show_video:
                    try:
                        cv2.imshow('Enhanced Qwen + OpenCV Hybrid Tracking', frame)
                        if cv2.waitKey(1) & 0xFF == ord('q'):
                            break
                    except cv2.error:
                        print("警告: OpenCV没有GUI支持，无法显示视频窗口")
                        show_video = False

                # 写入输出视频
                if output_path:
                    out.write(frame)

                # 进度显示
                if frame_count % 30 == 0:
                    print(f"已处理 {frame_count}/{total_frames} 帧... (进度: {frame_count / total_frames * 100:.1f}%)")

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

            print(f"处理完成! 总共处理了 {frame_count} 帧")
            print(f"检测方法: 第1帧使用优化的Qwen API，后续帧使用{self.tracker_type}跟踪")
            if output_path:
                print(f"输出视频已保存: {output_path}")


def main():
    # 检查视频文件是否存在
    if not isinstance(CONFIG["video_source"], int) and not Path(CONFIG["video_source"]).exists():
        print(f"错误: 视频文件不存在 {CONFIG['video_source']}")
        print("请在代码顶部的CONFIG中修改video_source路径")
        return

    print("=" * 60)
    print("优化版 Qwen API + OpenCV 混合人物跟踪系统")
    print("=" * 60)

    print(f"视频源: {CONFIG['video_source']}")
    print(f"输出路径: {CONFIG['output_path']}")
    print(f"检测方法: 优化提示词的第1帧Qwen API检测 + 后续帧{CONFIG['tracker_type']}跟踪")
    print(f"置信度阈值: {CONFIG['conf_threshold']}")
    print(f"使用模型: {CONFIG['model']}")
    print("=" * 60)

    # 创建混合跟踪器
    tracker = QwenCVHybridTracker(CONFIG)

    # 处理视频
    tracker.process_video(CONFIG)


if __name__ == '__main__':
    main()
