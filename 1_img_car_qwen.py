import cv2
import numpy as np
import requests
import base64
import json
import re
from io import BytesIO
from PIL import Image
from pathlib import Path
import argparse

CONFIG = {
    "api_key": "sk-317747cf8e8047f3bc52a94c4f382f22",
    "model": "qwen2.5-vl-32b-instruct",
    "api_timeout": 120,
    "conf_threshold": 0.5,
    "max_image_size": 1024,  # 图片检测可以用更高分辨率
}


class ImageCarDetector:
    def __init__(self, api_key, model="qwen2.5-vl-32b-instruct"):
        self.api_key = api_key
        self.base_url = "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
        self.model = model
        self.scale_factor = 1.0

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

    def image_to_base64(self, image_path):
        """将图片转换为base64编码"""
        try:
            # 读取图片
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"无法读取图片: {image_path}")

            # 转换为RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            original_height, original_width = image_rgb.shape[:2]

            # 计算缩放比例
            max_size = CONFIG.get("max_image_size", 1024)
            scale = min(max_size / original_width, max_size / original_height)

            if scale < 1.0:
                new_width = int(original_width * scale)
                new_height = int(original_height * scale)
                pil_image = Image.fromarray(image_rgb).resize((new_width, new_height), Image.LANCZOS)
                self.scale_factor = scale
                print(f"图片已缩放: {original_width}x{original_height} -> {new_width}x{new_height}")
            else:
                pil_image = Image.fromarray(image_rgb)
                self.scale_factor = 1.0
                print(f"图片尺寸: {original_width}x{original_height}")

            # 转换为base64
            buffered = BytesIO()
            pil_image.save(buffered, format="JPEG", quality=90)
            img_str = base64.b64encode(buffered.getvalue()).decode()

            return img_str, original_width, original_height

        except Exception as e:
            print(f"图片处理错误: {e}")
            return None, None, None

    def detect_cars_api(self, image_path):
        """调用API检测图片中的汽车"""
        try:
            # 转换图片为base64
            image_base64, original_width, original_height = self.image_to_base64(image_path)
            if image_base64 is None:
                return []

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

            print("正在调用Qwen API进行检测...")
            response = requests.post(
                self.base_url,
                headers=headers,
                json=data,
                timeout=CONFIG.get("api_timeout", 120)
            )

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
        """解析API返回的检测结果"""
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

                if 'cars' in result:
                    for car in result['cars']:
                        if 'bbox' in car and len(car['bbox']) == 4:
                            x1, y1, x2, y2 = car['bbox']

                            # 验证坐标有效性
                            if x1 >= 0 and y1 >= 0 and x2 > x1 and y2 > y1:
                                conf = car.get('confidence', 0.8)
                                car_type = car.get('type', 'car')

                                detections.append({
                                    'bbox': [float(x1), float(y1), float(x2), float(y2)],
                                    'confidence': float(conf),
                                    'type': car_type
                                })
                                print(f"检测到车辆: [{x1}, {y1}, {x2}, {y2}], 置信度: {conf}, 类型: {car_type}")
                            else:
                                print(f"无效的边界框: [{x1}, {y1}, {x2}, {y2}]")

            except json.JSONDecodeError as e:
                print(f"JSON解析错误: {e}")
                # 尝试使用正则表达式提取坐标
                coord_pattern = r'\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]'
                coords = re.findall(coord_pattern, response_text)
                for coord in coords:
                    x1, y1, x2, y2 = map(int, coord)
                    if x1 >= 0 and y1 >= 0 and x2 > x1 and y2 > y1:
                        detections.append({
                            'bbox': [float(x1), float(y1), float(x2), float(y2)],
                            'confidence': 0.8,
                            'type': 'car'
                        })

        except Exception as e:
            print(f"解析检测结果错误: {e}")
            import traceback
            traceback.print_exc()

        # 缩放坐标回原始尺寸
        if self.scale_factor != 1.0:
            print(f"坐标缩放因子: {self.scale_factor}")
            for det in detections:
                det['bbox'][0] /= self.scale_factor  # x1
                det['bbox'][1] /= self.scale_factor  # y1
                det['bbox'][2] /= self.scale_factor  # x2
                det['bbox'][3] /= self.scale_factor  # y2

        print(f"最终检测结果: {len(detections)} 辆车")
        return detections

    def draw_detections(self, image_path, detections, output_path=None):
        """在图片上绘制检测结果"""
        try:
            # 读取原始图片
            image = cv2.imread(str(image_path))
            if image is None:
                print(f"无法读取图片: {image_path}")
                return None

            # 生成随机颜色
            colors = np.random.randint(0, 255, size=(len(detections) + 1, 3), dtype=np.uint8)

            # 绘制每个检测结果
            for i, det in enumerate(detections):
                x1, y1, x2, y2 = det['bbox']
                conf = det['confidence']
                car_type = det['type']

                # 确保坐标在图片范围内
                h, w = image.shape[:2]
                x1 = max(0, min(int(x1), w - 1))
                y1 = max(0, min(int(y1), h - 1))
                x2 = max(x1 + 1, min(int(x2), w))
                y2 = max(y1 + 1, min(int(y2), h))

                # 选择颜色
                color = colors[i % len(colors)].tolist()

                # 绘制边界框
                cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

                # 绘制标签
                label = f'{car_type} {conf:.2f}'
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]

                # 绘制标签背景
                cv2.rectangle(image, (x1, y1 - label_size[1] - 10),
                              (x1 + label_size[0], y1), color, -1)

                # 绘制标签文字
                cv2.putText(image, label, (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # 添加统计信息
            info_text = f'检测到 {len(detections)} 辆车'
            cv2.putText(image, info_text, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # 保存结果
            if output_path:
                cv2.imwrite(str(output_path), image)
                print(f"检测结果已保存: {output_path}")

            return image

        except Exception as e:
            print(f"绘制检测结果错误: {e}")
            return None

    def detect_and_visualize(self, image_path, output_path=None, show_result=True):
        """检测并可视化结果"""
        print(f"开始检测图片: {image_path}")

        # 检查图片文件是否存在
        if not Path(image_path).exists():
            print(f"错误: 图片文件不存在 {image_path}")
            return None, None

        # 进行检测
        detections = self.detect_cars_api(image_path)

        if not detections:
            print("未检测到任何车辆")
            return [], None

        # 绘制结果
        result_image = self.draw_detections(image_path, detections, output_path)

        # 显示结果
        if show_result and result_image is not None:
            try:
                cv2.imshow('Car Detection Result', result_image)
                print("按任意键关闭窗口...")
                cv2.waitKey(0)
                cv2.destroyAllWindows()
            except cv2.error:
                print("警告: OpenCV没有GUI支持，无法显示图片")

        return detections, result_image


def main():
    parser = argparse.ArgumentParser(description='汽车检测脚本')
    parser.add_argument('--input', '-i', required=True, help='输入图片路径')
    parser.add_argument('--output', '-o', help='输出图片路径')
    parser.add_argument('--no-show', action='store_true', help='不显示结果图片')

    args = parser.parse_args()

    # 如果没有指定输出路径，自动生成
    if not args.output:
        input_path = Path(args.input)
        output_path = input_path.parent / f"{input_path.stem}_detected{input_path.suffix}"
    else:
        output_path = args.output

    print("=" * 50)
    print("Qwen API 汽车检测系统")
    print("=" * 50)
    print(f"输入图片: {args.input}")
    print(f"输出图片: {output_path}")
    print(f"使用模型: {CONFIG['model']}")
    print("=" * 50)

    # 创建检测器
    detector = ImageCarDetector(CONFIG["api_key"], CONFIG["model"])

    # 进行检测和可视化
    detections, result_image = detector.detect_and_visualize(
        args.input,
        output_path,
        show_result=not args.no_show
    )

    # 打印检测结果
    if detections:
        print(f"\n检测结果:")
        for i, det in enumerate(detections, 1):
            x1, y1, x2, y2 = det['bbox']
            print(f"车辆 {i}: 位置[{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}], "
                  f"置信度: {det['confidence']:.2f}, 类型: {det['type']}")
    else:
        print("未检测到任何车辆")


if __name__ == '__main__':
    # 如果没有命令行参数，使用默认测试
    import sys

    if len(sys.argv) == 1:
        print("使用示例:")
        print("python image_detector.py --input test.jpg --output result.jpg")
        print("python image_detector.py -i test.jpg")
        print("python image_detector.py -i test.jpg --no-show")

        # 简单测试模式
        test_image = input("请输入测试图片路径 (或按回车退出): ").strip()
        if test_image and Path(test_image).exists():
            detector = ImageCarDetector(CONFIG["api_key"], CONFIG["model"])
            detector.detect_and_visualize(test_image)
    else:
        main()