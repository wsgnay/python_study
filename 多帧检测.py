import cv2
import numpy as np
import requests
import base64
import json
import re
from io import BytesIO
from PIL import Image
from pathlib import Path


# 定义OpenCV字体常量（避免导入问题）
FONT_HERSHEY_SIMPLEX = 0
FONT_HERSHEY_PLAIN = 1
FONT_HERSHEY_DUPLEX = 2
FONT_HERSHEY_COMPLEX = 3

# 通过 qwen 检测多帧后面使用跟踪算法 来对检测到的目标进行跟踪

CONFIG = {
    "video_source": "video/input/p1.mp4",
    "output_path": "video/output/output.mp4",
    "api_key": "sk-317747cf8e8047f3bc52a94c4f382f22",
    "model": "qwen2.5-vl-72b-instruct",
    "api_timeout": 120,
    "conf_threshold": 0.5,  # 提高置信度阈值
    "show_video": True,
    "save_video": True,
    "max_image_size": 640,
    "tracker_type": "MIL",  # 推荐使用CSRT，精度更高
    
    # 改进的多帧检测策略
    "detection_frames": [1, 60, 150, 300],  # 增大检测间隔
    "min_detection_interval": 90,  # 增大最小检测间隔
    "max_detection_calls": 4,  # 减少API调用次数
    "iou_threshold": 0.1,  # 提高IoU阈值，更严格的重复判断
    
    # 新增去重相关配置
    "nms_threshold": 0.1,  # NMS阈值
    "min_bbox_size": 10,   # 最小边界框尺寸
    "tracker_memory_frames": 10,  # 跟踪器失效后的记忆帧数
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
            print(f"帧尺寸: {original_width}x{original_height}")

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
                                if conf >= CONFIG.get('conf_threshold', 0.5):
                                    detections.append({
                                        'bbox': [float(x1), float(y1), float(x2), float(y2)],
                                        'confidence': float(conf)
                                    })
                                    print(f"检测到人物: [{x1}, {y1}, {x2}, {y2}], 置信度: {conf}")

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
                            'confidence': 0.6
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
        self.colors = np.random.randint(0, 255, (100, 3))  # 增加颜色数量
        self.next_tracker_id = 0  # 用于分配唯一ID
        
        # 多帧检测相关配置
        self.detection_frames = config.get("detection_frames", [1, 60, 150, 300])
        self.min_detection_interval = config.get("min_detection_interval", 90)
        self.max_detection_calls = config.get("max_detection_calls", 4)
        self.iou_threshold = config.get("iou_threshold", 0.5)
        self.nms_threshold = config.get("nms_threshold", 0.4)
        self.min_bbox_size = config.get("min_bbox_size", 10)
        self.tracker_memory_frames = config.get("tracker_memory_frames", 10)
        
        self.detection_count = 0
        self.last_detection_frame = 0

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

    def calculate_iou(self, box1, box2):
        """改进的IoU计算，支持多种格式"""
        # 统一转换为 [x1, y1, x2, y2] 格式
        def normalize_box(box):
            if isinstance(box, (tuple, list)) and len(box) == 4:
                if isinstance(box, tuple):  # (x, y, w, h) 格式
                    x, y, w, h = box
                    return [x, y, x + w, y + h]
                else:  # [x1, y1, x2, y2] 格式
                    return box
            elif isinstance(box, dict) and 'bbox' in box:
                return box['bbox']
            else:
                return box
        
        box1 = normalize_box(box1)
        box2 = normalize_box(box2)
        
        # 计算交集
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        
        # 计算并集
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0

    def non_max_suppression(self, detections, iou_threshold=None):
        """对检测结果应用非极大值抑制，去除重复检测"""
        if not detections:
            return []
        
        if iou_threshold is None:
            iou_threshold = self.nms_threshold
        
        # 按置信度排序
        detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)
        
        keep = []
        
        for i, detection in enumerate(detections):
            should_keep = True
            
            for kept_detection in keep:
                iou = self.calculate_iou(detection, kept_detection)
                if iou > iou_threshold:
                    should_keep = False
                    print(f"NMS过滤重复检测 (IoU={iou:.3f} > {iou_threshold})")
                    break
            
            if should_keep:
                keep.append(detection)
        
        print(f"NMS: {len(detections)} -> {len(keep)} 检测框")
        return keep

    def should_detect_frame(self, frame_number):
        """判断是否应该在当前帧进行检测"""
        # 检查是否已达到最大检测次数
        if self.detection_count >= self.max_detection_calls:
            return False
        
        # 检查是否在预定义的检测帧列表中
        if frame_number in self.detection_frames:
            return True
        
        # 检查是否满足最小间隔要求
        if frame_number - self.last_detection_frame >= self.min_detection_interval:
            return True
        
        return False

    def filter_new_detections(self, detections):
        """改进的新检测过滤方法"""
        if not detections:
            return []
        
        # 1. 首先对检测结果进行NMS去重
        detections = self.non_max_suppression(detections)
        
        new_detections = []
        
        for detection in detections:
            is_new = True
            best_iou = 0.0
            
            # 2. 与所有活跃跟踪器比较
            for tracker_info in self.trackers:
                if tracker_info['active']:
                    x, y, w, h = tracker_info['bbox']
                    tracker_box = [x, y, x + w, y + h]
                    
                    iou = self.calculate_iou(tracker_box, detection)
                    best_iou = max(best_iou, iou)
                    
                    # 使用配置的IoU阈值
                    if iou > self.iou_threshold:
                        is_new = False
                        print(f"检测被过滤 (IoU={iou:.3f} > {self.iou_threshold})")
                        break
            
            # 3. 检查与最近失效的跟踪器的重叠
            for tracker_info in self.trackers:
                if not tracker_info['active'] and tracker_info['lost_frames'] <= self.tracker_memory_frames:
                    x, y, w, h = tracker_info['bbox']
                    tracker_box = [x, y, x + w, y + h]
                    
                    iou = self.calculate_iou(tracker_box, detection)
                    if iou > 0.3:  # 对最近失效的跟踪器使用较低阈值
                        is_new = False
                        print(f"检测与最近失效跟踪器重叠 (IoU={iou:.3f})")
                        break
            
            if is_new:
                new_detections.append(detection)
                print(f"新检测通过: bbox={detection['bbox']}, conf={detection['confidence']:.3f}")
        
        return new_detections

    def add_new_trackers(self, frame, detections):
        """为新检测到的目标添加跟踪器"""
        new_detections = self.filter_new_detections(detections)
        
        print(f"发现 {len(new_detections)} 个新目标（总检测: {len(detections)}）")
        
        for detection in new_detections:
            x1, y1, x2, y2 = detection['bbox']
            
            # 验证边界框的有效性
            if x2 <= x1 or y2 <= y1:
                print(f"无效边界框被跳过: {detection['bbox']}")
                continue
                
            # 确保坐标在图像范围内
            height, width = frame.shape[:2]
            x1 = max(0, min(x1, width-1))
            y1 = max(0, min(y1, height-1))
            x2 = max(x1+1, min(x2, width))
            y2 = max(y1+1, min(y2, height))
            
            bbox = (int(x1), int(y1), int(x2 - x1), int(y2 - y1))
            
            # 检查bbox大小是否合理
            if bbox[2] < self.min_bbox_size or bbox[3] < self.min_bbox_size:
                print(f"边界框太小被跳过: {bbox} (最小尺寸: {self.min_bbox_size})")
                continue
            
            # 创建新跟踪器
            if self.tracker_type in self.tracker_types:
                tracker = self.tracker_types[self.tracker_type]()
            else:
                tracker = cv2.TrackerCSRT_create()
            
            # 初始化跟踪器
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
                    'created_frame': len([t for t in self.trackers]) + 1
                })
                print(f"新跟踪器 #{self.next_tracker_id} 添加成功，区域: {bbox}")
                self.next_tracker_id += 1
            else:
                print(f"跟踪器初始化失败: {bbox}")

    def initialize_trackers(self, frame, detections):
        """根据检测结果初始化跟踪器"""
        print(f"正在初始化 {len(detections)} 个 {self.tracker_type} 跟踪器...")
        
        # 对初始检测结果进行NMS
        detections = self.non_max_suppression(detections)
        
        for i, detection in enumerate(detections):
            x1, y1, x2, y2 = detection['bbox']
            
            # 验证边界框的有效性
            if x2 <= x1 or y2 <= y1:
                print(f"无效边界框被跳过: {detection['bbox']}")
                continue
                
            bbox = (int(x1), int(y1), int(x2 - x1), int(y2 - y1))
            
            # 检查bbox大小是否合理
            if bbox[2] < self.min_bbox_size or bbox[3] < self.min_bbox_size:
                print(f"边界框太小被跳过: {bbox}")
                continue
            
            # 创建跟踪器
            if self.tracker_type in self.tracker_types:
                tracker = self.tracker_types[self.tracker_type]()
            else:
                tracker = cv2.TrackerCSRT_create()
            
            # 初始化跟踪器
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
                    'created_frame': 1
                })
                print(f"跟踪器 #{self.next_tracker_id} 初始化成功，区域: {bbox}")
                self.next_tracker_id += 1

    def update_trackers(self, frame):
        """改进的跟踪器更新方法"""
        active_trackers = 0
        
        for tracker_info in self.trackers:
            if tracker_info['active']:
                success, bbox = tracker_info['tracker'].update(frame)
                
                if success:
                    # 验证跟踪结果的合理性
                    x, y, w, h = bbox
                    height, width = frame.shape[:2]
                    
                    # 检查边界框是否在图像范围内
                    if (x >= 0 and y >= 0 and 
                        x + w <= width and y + h <= height and 
                        w > 5 and h > 5):  # 最小尺寸检查
                        
                        tracker_info['bbox'] = bbox
                        tracker_info['lost_frames'] = 0
                        active_trackers += 1
                    else:
                        tracker_info['lost_frames'] += 1
                        print(f"跟踪器 #{tracker_info['id']} 边界框无效: {bbox}")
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
                    color = [int(c * 0.6) for c in color]
                
                # 绘制边界框
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                
                # 绘制标签
                label = 'person'
                # confidence = tracker_info['confidence']
                # tracker_id = tracker_info['id']
                
                full_label = f"{label} "
                # full_label = f"{label} #{tracker_id} ({confidence:.2f})"
                
                label_size = cv2.getTextSize(full_label, FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                cv2.rectangle(frame, (x, y - label_size[1] - 8),
                              (x + label_size[0], y), color, -1)
                cv2.putText(frame, full_label, (x, y - 4),
                            FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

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
        print(f"IoU阈值: {self.iou_threshold}")
        print(f"NMS阈值: {self.nms_threshold}")
        if output_path:
            print(f"输出文件: {output_path}")

        frame_count = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1

                # 检查是否需要进行检测
                if self.should_detect_frame(frame_count):
                    print("=" * 50)
                    print(f"正在处理第 {frame_count} 帧（检测 #{self.detection_count + 1}）...")
                    
                    detections = self.detector.detect_frame(frame, frame_count)
                    self.detection_count += 1
                    self.last_detection_frame = frame_count
                    
                    if detections:
                        if frame_count == 1:
                            # 第一帧：初始化所有跟踪器
                            self.initialize_trackers(frame, detections)
                            print(f"第一帧处理完成，共初始化 {len(self.trackers)} 个跟踪器")
                        else:
                            # 后续帧：添加新发现的目标
                            old_count = len([t for t in self.trackers if t['active']])
                            self.add_new_trackers(frame, detections)
                            new_count = len([t for t in self.trackers if t['active']])
                            if new_count > old_count:
                                print(f"添加了 {new_count - old_count} 个新跟踪器")
                    else:
                        print(f"第 {frame_count} 帧未检测到新的人物")
                    print("=" * 50)
                else:
                    # 使用OpenCV跟踪器更新
                    self.update_trackers(frame)

                # 绘制跟踪结果
                frame = self.draw_trackers(frame)

                # 添加状态信息
                active_count = len([t for t in self.trackers if t['active']])
                total_count = len(self.trackers)
                cv2.putText(frame, f'Tracking: {active_count}/{total_count} persons', (10, 30),
                            FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                # 显示检测信息
                detection_info = f'API calls: {self.detection_count}/{self.max_detection_calls}'
                cv2.putText(frame, detection_info, (10, 70),
                            FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

                # 显示帧数和方法信息
                cv2.putText(frame, f'Frame: {frame_count}/{total_frames}', (10, 110),
                            FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                
                method_text = f'Method: Enhanced Multi-frame Qwen + {self.tracker_type} Tracking'
                cv2.putText(frame, method_text, (10, height - 20),
                            FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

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
                    if active_count > 0:
                        print(f"当前跟踪 {active_count} 个目标，已使用 {self.detection_count} 次API调用")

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
            print(f"检测策略: 在第 {self.detection_frames[:self.detection_count]} 帧使用了Qwen API")
            print(f"总API调用次数: {self.detection_count}")
            print(f"最终跟踪目标数: {len([t for t in self.trackers if t['active']])}")
            if output_path:
                print(f"输出视频已保存: {output_path}")

    def print_tracking_summary(self):
        """打印跟踪总结信息"""
        print("\n" + "="*60)
        print("跟踪总结")
        print("="*60)
        
        active_trackers = [t for t in self.trackers if t['active']]
        inactive_trackers = [t for t in self.trackers if not t['active']]
        
        print(f"总跟踪器数量: {len(self.trackers)}")
        print(f"活跃跟踪器: {len(active_trackers)}")
        print(f"失效跟踪器: {len(inactive_trackers)}")
        print(f"API调用次数: {self.detection_count}/{self.max_detection_calls}")
        
        if active_trackers:
            print("\n活跃跟踪器详情:")
            for tracker in active_trackers:
                print(f"  ID #{tracker['id']}: 置信度={tracker['confidence']:.3f}, "
                      f"创建帧={tracker['created_frame']}, 失误帧数={tracker['lost_frames']}")
        
        print("="*60)


def main():
    # 检查视频文件是否存在
    if not isinstance(CONFIG["video_source"], int) and not Path(CONFIG["video_source"]).exists():
        print(f"错误: 视频文件不存在 {CONFIG['video_source']}")
        print("请在代码顶部的CONFIG中修改video_source路径")
        return

    print("=" * 60)
    print("增强版 Qwen API + OpenCV 混合人物跟踪系统")
    print("主要改进:")
    print("- 非极大值抑制(NMS)去重")
    print("- 改进的IoU计算和阈值")
    print("- 跟踪器失效记忆机制")
    print("- 边界框有效性验证")
    print("- 优化的检测策略")
    print("=" * 60)

    print(f"视频源: {CONFIG['video_source']}")
    print(f"输出路径: {CONFIG['output_path']}")
    print(f"检测策略: 多帧检测 (最多 {CONFIG['max_detection_calls']} 次API调用)")
    print(f"检测帧: {CONFIG['detection_frames']}")
    print(f"跟踪算法: {CONFIG['tracker_type']}")
    print(f"置信度阈值: {CONFIG['conf_threshold']}")
    print(f"IoU阈值: {CONFIG['iou_threshold']}")
    print(f"NMS阈值: {CONFIG['nms_threshold']}")
    print(f"最小边界框尺寸: {CONFIG['min_bbox_size']}")
    print(f"使用模型: {CONFIG['model']}")
    print("=" * 60)

    # 创建增强版混合跟踪器
    tracker = QwenCVHybridTracker(CONFIG)

    # 处理视频
    tracker.process_video(CONFIG)
    
    # 打印跟踪总结
    tracker.print_tracking_summary()


if __name__ == '__main__':
    main()
                