import cv2
import numpy as np
import requests
import base64
import json
import re
from io import BytesIO
from PIL import Image
from pathlib import Path

# 定义OpenCV字体常量
FONT_HERSHEY_SIMPLEX = 0
FONT_HERSHEY_PLAIN = 1
FONT_HERSHEY_DUPLEX = 2
FONT_HERSHEY_COMPLEX = 3

# 修正后的配置
CONFIG = {
    "video_source": "video/input/p1.mp4",
    "output_path": "video/output/p1_多帧_output.mp4",
    "api_key": "sk-317747cf8e8047f3bc52a94c4f382f22",
    "model": "qwen2.5-vl-72b-instruct",
    "api_timeout": 120,
    "conf_threshold": 0.5,
    "show_video": True,
    "save_video": True,
    "max_image_size": 640,
    "tracker_type": "MIL",

    # 检测策略配置
    "detection_frames": [1, 60, 150, 300],
    "min_detection_interval": 90,
    "max_detection_calls": 4,

    # 去重配置
    "iou_threshold": 0.01,
    "nms_threshold": 0.3,
    "min_bbox_size": 5,

    # 连续跟踪配置 - 关键修改
    "max_lost_frames": 30,  # 增加容忍度，不要立即删除
    "enable_boundary_check": True,
    "boundary_margin": 20,  # 增加边界容忍
    "enable_confidence_decay": False,  # 关闭置信度衰减，保持跟踪稳定
    "tracker_memory_frames": 10,
}


class QwenFirstFrameDetector:
    def __init__(self, api_key, model="qwen2.5-vl-72b-instruct"):
        self.api_key = api_key
        self.base_url = "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
        self.model = model
        self.scale_factor = 1.0

        self.detection_prompt = """这是一张无人机航拍视频帧，请检测图像中的所有人物。
由于是航拍视角，人物可能会显得很小，请仔细观察：
1. 注意人的形状特征：头部、身体轮廓
2. 区分人物和其他小物体（如车辆、动物、垃圾桶等）
3. 即使人物很小也要标注出来
4. 特别注意可能新出现的人物或之前遗漏的人物
5. 仔细检查画面边缘和阴影区域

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
            print(f"帧已缩放: {original_width}x{original_height} -> {new_width}x{new_height}")
        else:
            pil_image = Image.fromarray(frame_rgb)
            self.scale_factor = 1.0

        buffered = BytesIO()
        pil_image.save(buffered, format="JPEG", quality=90)
        img_str = base64.b64encode(buffered.getvalue()).decode()
        return img_str

    def detect_frame(self, frame, frame_number):
        try:
            print(f"正在使用Qwen API检测第 {frame_number} 帧中的人物...")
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
                return []

            # 提取JSON
            json_pattern = r'```json\s*(.*?)\s*```'
            json_match = re.search(json_pattern, response_text, re.DOTALL)
            if json_match:
                json_str = json_match.group(1).strip()
            else:
                json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
                if json_match:
                    json_str = json_match.group()
                else:
                    return []

            try:
                result = json.loads(json_str)
                persons_key = 'persons' if 'persons' in result else 'people'

                if persons_key in result:
                    for person in result[persons_key]:
                        if 'bbox' in person and len(person['bbox']) == 4:
                            x1, y1, x2, y2 = person['bbox']
                            if x1 >= 0 and y1 >= 0 and x2 > x1 and y2 > y1:
                                conf = person.get('confidence', 0.8)
                                if conf >= CONFIG.get('conf_threshold', 0.5):
                                    detections.append({
                                        'bbox': [float(x1), float(y1), float(x2), float(y2)],
                                        'confidence': float(conf)
                                    })

            except json.JSONDecodeError:
                coord_pattern = r'\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]'
                coords = re.findall(coord_pattern, response_text)
                for coord in coords:
                    x1, y1, x2, y2 = map(int, coord)
                    if x1 >= 0 and y1 >= 0 and x2 > x1 and y2 > y1:
                        detections.append({
                            'bbox': [float(x1), float(y1), float(x2), float(y2)],
                            'confidence': 0.6
                        })

        except Exception as e:
            print(f"解析检测结果错误: {e}")

        # 坐标缩放
        if self.scale_factor != 1.0:
            for det in detections:
                det['bbox'][0] /= self.scale_factor
                det['bbox'][1] /= self.scale_factor
                det['bbox'][2] /= self.scale_factor
                det['bbox'][3] /= self.scale_factor

        print(f"最终检测结果: {len(detections)} 个人物")
        return detections


class ContinuousQwenCVHybridTracker:
    def __init__(self, config):
        self.detector = QwenFirstFrameDetector(config["api_key"], config["model"])
        self.tracker_type = config["tracker_type"]
        self.trackers = []
        self.colors = np.random.randint(0, 255, (100, 3))
        self.next_tracker_id = 0

        # 检测策略配置
        self.detection_frames = config.get("detection_frames", [1, 60, 150, 300])
        self.min_detection_interval = config.get("min_detection_interval", 90)
        self.max_detection_calls = config.get("max_detection_calls", 4)
        self.detection_count = 0
        self.last_detection_frame = 0

        # 去重配置
        self.iou_threshold = config.get("iou_threshold", 0.05)
        self.nms_threshold = config.get("nms_threshold", 0.3)
        self.min_bbox_size = config.get("min_bbox_size", 5)
        self.tracker_memory_frames = config.get("tracker_memory_frames", 10)

        # 连续跟踪配置
        self.max_lost_frames = config.get("max_lost_frames", 20)
        self.enable_boundary_check = config.get("enable_boundary_check", True)
        self.boundary_margin = config.get("boundary_margin", 20)
        self.enable_confidence_decay = config.get("enable_confidence_decay", False)

        # 跟踪器类型
        self.tracker_types = {
            'BOOSTING': cv2.legacy.TrackerBoosting_create,
            'MIL': cv2.legacy.TrackerMIL_create,
            'KCF': cv2.legacy.TrackerKCF_create,
            'TLD': cv2.legacy.TrackerTLD_create,
            'MEDIANFLOW': cv2.legacy.TrackerMedianFlow_create,
            'MOSSE': cv2.legacy.TrackerMOSSE_create,
            'CSRT': cv2.TrackerCSRT_create,
        }

    def calculate_iou(self, box1, box2):
        """IoU计算"""

        def normalize_box(box):
            if isinstance(box, (tuple, list)) and len(box) == 4:
                if isinstance(box, tuple):  # (x, y, w, h)
                    x, y, w, h = box
                    return [x, y, x + w, y + h]
                else:  # [x1, y1, x2, y2]
                    return box
            elif isinstance(box, dict) and 'bbox' in box:
                return box['bbox']
            return box

        box1 = normalize_box(box1)
        box2 = normalize_box(box2)

        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        if x2 <= x1 or y2 <= y1:
            return 0.0

        intersection = (x2 - x1) * (y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0.0

    def calculate_overlap_ratio(self, box1, box2):
        """重叠比例计算"""

        def normalize_box(box):
            if isinstance(box, (tuple, list)) and len(box) == 4:
                if isinstance(box, tuple):
                    x, y, w, h = box
                    return [x, y, x + w, y + h]
                return box
            elif isinstance(box, dict) and 'bbox' in box:
                return box['bbox']
            return box

        box1 = normalize_box(box1)
        box2 = normalize_box(box2)

        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        if x2 <= x1 or y2 <= y1:
            return 0.0

        intersection = (x2 - x1) * (y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

        smaller_area = min(area1, area2)
        return intersection / smaller_area if smaller_area > 0 else 0.0

    def non_max_suppression(self, detections, iou_threshold=None):
        """NMS去重"""
        if not detections:
            return []

        if iou_threshold is None:
            iou_threshold = self.nms_threshold

        detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)
        keep = []

        for detection in detections:
            should_keep = True
            for kept_detection in keep:
                iou = self.calculate_iou(detection, kept_detection)
                if iou > iou_threshold:
                    should_keep = False
                    break
            if should_keep:
                keep.append(detection)

        print(f"NMS: {len(detections)} -> {len(keep)} 检测框")
        return keep

    def should_detect_frame(self, frame_number):
        """判断是否需要检测"""
        if self.detection_count >= self.max_detection_calls:
            return False
        if frame_number in self.detection_frames:
            return True
        if frame_number - self.last_detection_frame >= self.min_detection_interval:
            return True
        return False

    def filter_new_detections(self, detections):
        """过滤新检测 - 只与现有跟踪器比较，不删除跟踪器"""
        if not detections:
            return []

        print(f"过滤新检测：输入 {len(detections)} 个检测")

        # 1. NMS去重
        detections = self.non_max_suppression(detections)

        # 2. 与现有活跃跟踪器比较
        new_detections = []

        for detection in detections:
            det_bbox = detection['bbox']
            is_new = True

            # 只与活跃的跟踪器比较
            for tracker_info in self.trackers:
                if tracker_info['active']:
                    tracker_bbox = tracker_info['bbox']
                    x, y, w, h = tracker_bbox
                    tracker_bbox_converted = [x, y, x + w, y + h]

                    # 计算重叠
                    iou = self.calculate_iou(det_bbox, tracker_bbox_converted)
                    overlap_ratio = self.calculate_overlap_ratio(det_bbox, tracker_bbox_converted)

                    # 如果有重叠，认为是已存在的目标
                    if iou > self.iou_threshold or overlap_ratio > 0.3:
                        is_new = False
                        print(f"检测与跟踪器 #{tracker_info['id']} 重叠 (IoU={iou:.3f})")
                        break

            if is_new:
                new_detections.append(detection)
                print(f"新检测通过: {det_bbox}")

        print(f"过滤结果：{len(new_detections)} 个新检测")
        return new_detections

    def update_trackers(self, frame):
        """更新跟踪器 - 这里是关键，不要删除，只更新"""
        active_trackers = 0

        for tracker_info in self.trackers:
            if tracker_info['active']:
                try:
                    success, bbox = tracker_info['tracker'].update(frame)

                    if success:
                        # 验证边界框
                        x, y, w, h = bbox
                        height, width = frame.shape[:2]

                        # 检查是否严重超出边界
                        if self.enable_boundary_check:
                            if (x + w < -self.boundary_margin or x > width + self.boundary_margin or
                                    y + h < -self.boundary_margin or y > height + self.boundary_margin):
                                print(f"跟踪器 #{tracker_info['id']} 超出边界太远，标记失效")
                                tracker_info['lost_frames'] += 1
                            else:
                                # 更新位置
                                tracker_info['bbox'] = bbox
                                tracker_info['lost_frames'] = 0
                                active_trackers += 1
                        else:
                            # 不检查边界，直接更新
                            tracker_info['bbox'] = bbox
                            tracker_info['lost_frames'] = 0
                            active_trackers += 1
                    else:
                        tracker_info['lost_frames'] += 1
                        print(f"跟踪器 #{tracker_info['id']} 跟踪失败，丢失帧数: {tracker_info['lost_frames']}")

                    # 只有长期失败才标记为非活跃
                    if tracker_info['lost_frames'] > self.max_lost_frames:
                        print(f"跟踪器 #{tracker_info['id']} 长期失效，标记为非活跃")
                        tracker_info['active'] = False

                except Exception as e:
                    print(f"跟踪器 #{tracker_info['id']} 更新异常: {e}")
                    tracker_info['lost_frames'] += 1

        return active_trackers

    def initialize_trackers(self, frame, detections):
        """初始化跟踪器"""
        print(f"初始化 {len(detections)} 个跟踪器...")

        detections = self.non_max_suppression(detections)

        for detection in detections:
            x1, y1, x2, y2 = detection['bbox']
            bbox = (int(x1), int(y1), int(x2 - x1), int(y2 - y1))

            if bbox[2] < self.min_bbox_size or bbox[3] < self.min_bbox_size:
                continue

            if self.tracker_type in self.tracker_types:
                tracker = self.tracker_types[self.tracker_type]()
            else:
                tracker = cv2.TrackerCSRT_create()

            success = tracker.init(frame, bbox)

            if success:
                self.trackers.append({
                    'tracker': tracker,
                    'bbox': bbox,
                    'id': self.next_tracker_id,
                    'active': True,
                    'confidence': detection['confidence'],
                    'color': self.colors[self.next_tracker_id % 100].tolist(),
                    'lost_frames': 0,
                    'created_frame': 1,
                })
                print(f"✅ 跟踪器 #{self.next_tracker_id} 初始化成功")
                self.next_tracker_id += 1

    def add_new_trackers(self, frame, detections, frame_number):
        """只添加新跟踪器，不删除现有的"""
        # 过滤出真正的新检测
        new_detections = self.filter_new_detections(detections)

        print(f"准备添加 {len(new_detections)} 个新跟踪器")

        for detection in new_detections:
            x1, y1, x2, y2 = detection['bbox']
            bbox = (int(x1), int(y1), int(x2 - x1), int(y2 - y1))

            if bbox[2] < self.min_bbox_size or bbox[3] < self.min_bbox_size:
                continue

            if self.tracker_type in self.tracker_types:
                tracker = self.tracker_types[self.tracker_type]()
            else:
                tracker = cv2.TrackerCSRT_create()

            success = tracker.init(frame, bbox)

            if success:
                self.trackers.append({
                    'tracker': tracker,
                    'bbox': bbox,
                    'id': self.next_tracker_id,
                    'active': True,
                    'confidence': detection['confidence'],
                    'color': self.colors[self.next_tracker_id % 100].tolist(),
                    'lost_frames': 0,
                    'created_frame': frame_number,
                })
                print(f"✅ 新跟踪器 #{self.next_tracker_id} 添加成功")
                self.next_tracker_id += 1

    def draw_trackers(self, frame):
        """绘制跟踪结果"""
        for tracker_info in self.trackers:
            if tracker_info['active']:
                x, y, w, h = [int(v) for v in tracker_info['bbox']]
                color = tracker_info['color']

                # 根据丢失帧数调整颜色
                if tracker_info['lost_frames'] > 0:
                    alpha = max(0.3, 1.0 - tracker_info['lost_frames'] / self.max_lost_frames)
                    color = [int(c * alpha) for c in color]

                # 绘制边界框
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

                # 绘制标签
                # label = f"Person #{tracker_info['id']}"
                label = f"person"
                # if tracker_info['lost_frames'] > 0:
                #     label += f" (lost:{tracker_info['lost_frames']})"

                label_size = cv2.getTextSize(label, FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                cv2.rectangle(frame, (x, y - label_size[1] - 8),
                              (x + label_size[0], y), color, -1)
                cv2.putText(frame, label, (x, y - 4),
                            FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return frame

    def get_tracking_stats(self):
        """获取跟踪统计"""
        active_count = len([t for t in self.trackers if t['active']])
        inactive_count = len([t for t in self.trackers if not t['active']])

        return {
            'active_trackers': active_count,
            'inactive_trackers': inactive_count,
            'total_trackers': len(self.trackers),
            'api_calls_used': self.detection_count,
            'api_calls_max': self.max_detection_calls
        }

    def process_video(self, config):
        video_source = config["video_source"]
        output_path = config["output_path"] if config["save_video"] else None
        show_video = config["show_video"]

        if isinstance(video_source, int):
            cap = cv2.VideoCapture(video_source)
        else:
            cap = cv2.VideoCapture(str(video_source))

        if not cap.isOpened():
            print(f"错误: 无法打开视频源 {video_source}")
            return

        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if output_path:
            output_dir = Path(output_path).parent
            output_dir.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        print(f"开始连续跟踪处理...")
        print(f"视频: {video_source}")
        print(f"分辨率: {width}x{height}, FPS: {fps}")
        print(f"配置: 跟踪器={self.tracker_type}, 最大丢失帧={self.max_lost_frames}")

        frame_count = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1

                if self.should_detect_frame(frame_count):
                    print("=" * 50)
                    print(f"第 {frame_count} 帧 - 执行检测")

                    detections = self.detector.detect_frame(frame, frame_count)
                    self.detection_count += 1
                    self.last_detection_frame = frame_count

                    if detections:
                        if frame_count == 1:
                            # 第一帧：初始化所有跟踪器
                            self.initialize_trackers(frame, detections)
                        else:
                            # 后续帧：只添加新的，不删除现有的
                            old_count = len([t for t in self.trackers if t['active']])
                            self.add_new_trackers(frame, detections, frame_count)
                            new_count = len([t for t in self.trackers if t['active']])
                            print(f"活跃跟踪器: {old_count} -> {new_count}")

                    print("=" * 50)

                # 每帧都更新跟踪器
                active_count = self.update_trackers(frame)

                # 绘制结果
                frame = self.draw_trackers(frame)

                # 添加状态信息
                stats = self.get_tracking_stats()
                cv2.putText(frame, f'Active: {stats["active_trackers"]} | Total: {stats["total_trackers"]}',
                            (10, 30), FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                cv2.putText(frame, f'API: {stats["api_calls_used"]}/{stats["api_calls_max"]} | Frame: {frame_count}',
                            (10, 70), FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

                cv2.putText(frame, f'Continuous Tracking: {self.tracker_type}',
                            (10, height - 20), FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

                if show_video:
                    try:
                        cv2.imshow('Continuous Tracking', frame)
                        if cv2.waitKey(1) & 0xFF == ord('q'):
                            break
                    except cv2.error:
                        show_video = False

                if output_path:
                    out.write(frame)

                if frame_count % 30 == 0:
                    print(f"处理进度: {frame_count}/{total_frames} ({frame_count / total_frames * 100:.1f}%) | "
                          f"活跃跟踪器: {stats['active_trackers']}")

        except KeyboardInterrupt:
            print("\n用户中断...")

        finally:
            cap.release()
            if output_path:
                out.release()
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass

            final_stats = self.get_tracking_stats()
            print(f"\n处理完成！")
            print(f"总帧数: {frame_count}")
            print(f"总创建跟踪器: {len(self.trackers)}")
            print(f"最终活跃跟踪器: {final_stats['active_trackers']}")
            print(f"API调用: {final_stats['api_calls_used']}")
            if output_path:
                print(f"输出: {output_path}")


def main():
    if not isinstance(CONFIG["video_source"], int) and not Path(CONFIG["video_source"]).exists():
        print(f"错误: 视频文件不存在 {CONFIG['video_source']}")
        print("请在代码顶部的CONFIG中修改video_source路径")
        return

    print("=" * 60)
    print("🎯 连续跟踪版 Qwen + OpenCV 混合跟踪系统")
    print("核心特点:")
    print("✅ 真正的连续跟踪 - 跟踪器持续跟随目标")
    print("✅ 智能去重 - 只过滤重复，不删除现有跟踪器")
    print("✅ 渐进消失 - 目标离开时跟踪框逐渐淡化")
    print("✅ 容错机制 - 增加丢失帧容忍度")
    print("=" * 60)

    print(f"📁 视频源: {CONFIG['video_source']}")
    print(f"📁 输出路径: {CONFIG['output_path']}")
    print(f"🔧 连续跟踪配置:")
    print(f"   跟踪算法: {CONFIG['tracker_type']}")
    print(f"   最大丢失帧数: {CONFIG['max_lost_frames']} (容忍度)")
    print(f"   IoU阈值: {CONFIG['iou_threshold']} (去重敏感度)")
    print(f"   边界容忍: {CONFIG['boundary_margin']} 像素")
    print(f"   置信度衰减: {CONFIG['enable_confidence_decay']}")
    print("=" * 60)

    # 创建连续跟踪器
    tracker = ContinuousQwenCVHybridTracker(CONFIG)

    # 处理视频
    tracker.process_video(CONFIG)


if __name__ == '__main__':
    main()