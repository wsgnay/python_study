import cv2
import numpy as np
from pathlib import Path
import argparse

# 手动选取 区域进行追踪

DEFAULT_CONFIG = {
    "video_source": "video/input/car.mp4",
    "output_path": "video/output/tracked_cars_output.mp4",
    # "video_source": "6.mp4",  # 默认视频文件路径，或者用 0 表示摄像头
    # "output_path": "tracked_output.mp4",  # 默认输出视频路径
    "tracker_type": "KCF",  # 默认跟踪算法
    "multi_region": True,  # 默认单区域跟踪
}



class ManualRegionTracker:
    def __init__(self, tracker_type="KCF"):
        """
        手动区域跟踪器

        Args:
            tracker_type: 跟踪算法类型 ("KCF", "CSRT", "MOSSE", "MIL", "TLD", "MEDIANFLOW")
        """
        self.tracker_type = tracker_type
        self.tracker = None
        self.is_tracking = False
        self.bbox = None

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

        # 创建跟踪器
        if tracker_type in self.tracker_types:
            self.tracker = self.tracker_types[tracker_type]()
        else:
            print(f"不支持的跟踪器类型: {tracker_type}")
            print(f"支持的类型: {list(self.tracker_types.keys())}")
            self.tracker = cv2.TrackerCSRT_create()  # 默认使用CSRT

        # 鼠标事件相关
        self.selecting = False
        self.start_point = None
        self.end_point = None
        self.current_frame = None

    def mouse_callback(self, event, x, y, flags, param):
        """鼠标回调函数，用于选择跟踪区域"""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.selecting = True
            self.start_point = (x, y)
            self.end_point = (x, y)

        elif event == cv2.EVENT_MOUSEMOVE:
            if self.selecting:
                self.end_point = (x, y)

        elif event == cv2.EVENT_LBUTTONUP:
            self.selecting = False
            self.end_point = (x, y)

            # 计算边界框
            x1 = min(self.start_point[0], self.end_point[0])
            y1 = min(self.start_point[1], self.end_point[1])
            x2 = max(self.start_point[0], self.end_point[0])
            y2 = max(self.start_point[1], self.end_point[1])

            # 确保有效的选择区域
            if abs(x2 - x1) > 10 and abs(y2 - y1) > 10:
                self.bbox = (x1, y1, x2 - x1, y2 - y1)
                print(f"选择的区域: {self.bbox}")

                # 初始化跟踪器
                self.tracker = self.tracker_types[self.tracker_type]()
                success = self.tracker.init(self.current_frame, self.bbox)
                if success:
                    self.is_tracking = True
                    print(f"跟踪器初始化成功，使用 {self.tracker_type} 算法")
                else:
                    print("跟踪器初始化失败")

    def draw_selection(self, frame):
        """绘制选择框"""
        if self.selecting and self.start_point and self.end_point:
            cv2.rectangle(frame, self.start_point, self.end_point, (0, 255, 0), 2)
        return frame

    def draw_tracking_box(self, frame, bbox, success=True):
        """绘制跟踪框"""
        if bbox:
            x, y, w, h = [int(v) for v in bbox]
            color = (0, 255, 0) if success else (0, 0, 255)  # 绿色=成功，红色=失败
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

            # 添加跟踪信息
            label = f"{self.tracker_type} - {'Tracking' if success else 'Lost'}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(frame, (x, y - label_size[1] - 10),
                          (x + label_size[0], y), color, -1)
            cv2.putText(frame, label, (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return frame

    def process_video(self, video_source, output_path=None, show_fps=True):
        """
        处理视频

        Args:
            video_source: 视频源（文件路径或摄像头ID）
            output_path: 输出视频路径（可选）
            show_fps: 是否显示FPS
        """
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

        print(f"视频信息: {width}x{height}, {fps} FPS, 总帧数: {total_frames}")

        # 设置输出视频
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        # 创建窗口并设置鼠标回调
        window_name = 'Manual Region Tracker'
        cv2.namedWindow(window_name)  # 移除WINDOW_RESIZABLE参数
        cv2.setMouseCallback(window_name, self.mouse_callback)

        frame_count = 0
        fps_counter = 0
        fps_timer = cv2.getTickCount()

        print("\n使用说明:")
        print("1. 用鼠标拖拽选择要跟踪的区域")
        print("2. 松开鼠标后开始跟踪")
        print("3. 按 'r' 重置跟踪器")
        print("4. 按 's' 切换跟踪算法")
        print("5. 按 'q' 或 ESC 退出")
        print("-" * 50)

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("视频播放完毕或读取失败")
                    break

                frame_count += 1
                self.current_frame = frame.copy()

                # 跟踪处理
                if self.is_tracking and self.tracker:
                    success, bbox = self.tracker.update(frame)
                    if success:
                        frame = self.draw_tracking_box(frame, bbox, True)
                        self.bbox = bbox
                    else:
                        # 跟踪失败，继续显示最后的位置
                        frame = self.draw_tracking_box(frame, self.bbox, False)
                        print(f"第 {frame_count} 帧: 跟踪失败")

                # 绘制选择框（如果正在选择）
                frame = self.draw_selection(frame)

                # 添加状态信息
                status_text = "请选择跟踪区域" if not self.is_tracking else f"正在跟踪 ({self.tracker_type})"
                cv2.putText(frame, status_text, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

                # 显示帧数
                cv2.putText(frame, f'Frame: {frame_count}/{total_frames}', (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                # 计算并显示FPS
                if show_fps:
                    fps_counter += 1
                    if fps_counter >= 30:  # 每30帧计算一次FPS
                        fps_current = 30 / ((cv2.getTickCount() - fps_timer) / cv2.getTickFrequency())
                        fps_counter = 0
                        fps_timer = cv2.getTickCount()

                    if 'fps_current' in locals():
                        cv2.putText(frame, f'FPS: {fps_current:.1f}', (10, 110),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                # 显示支持的快捷键
                cv2.putText(frame, "Press 'r': Reset | 's': Switch | 'q': Quit", (10, height - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

                # 显示视频
                cv2.imshow(window_name, frame)

                # 保存视频
                if output_path:
                    out.write(frame)

                # 处理按键
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:  # 'q' 或 ESC 退出
                    break
                elif key == ord('r'):  # 'r' 重置跟踪器
                    self.reset_tracker()
                elif key == ord('s'):  # 's' 切换跟踪算法
                    self.switch_tracker()

        except KeyboardInterrupt:
            print("\n用户中断")

        finally:
            # 释放资源
            cap.release()
            if output_path:
                out.release()
            cv2.destroyAllWindows()

            print(f"\n处理完成! 总共处理了 {frame_count} 帧")
            if output_path:
                print(f"输出视频已保存: {output_path}")

    def reset_tracker(self):
        """重置跟踪器"""
        self.is_tracking = False
        self.bbox = None
        self.selecting = False
        self.start_point = None
        self.end_point = None
        print("跟踪器已重置，请重新选择区域")

    def switch_tracker(self):
        """切换跟踪算法"""
        tracker_list = list(self.tracker_types.keys())
        current_index = tracker_list.index(self.tracker_type)
        next_index = (current_index + 1) % len(tracker_list)
        self.tracker_type = tracker_list[next_index]

        print(f"切换到跟踪算法: {self.tracker_type}")

        # 如果正在跟踪，需要重新初始化
        if self.is_tracking and self.bbox:
            self.tracker = self.tracker_types[self.tracker_type]()
            success = self.tracker.init(self.current_frame, self.bbox)
            if success:
                print(f"跟踪器重新初始化成功")
            else:
                print("跟踪器重新初始化失败")
                self.is_tracking = False


class MultiRegionTracker:
    """多区域跟踪器 - 可以同时跟踪多个手动选择的区域"""

    def __init__(self, tracker_type="CSRT"):
        self.tracker_type = tracker_type
        self.trackers = []  # 存储多个跟踪器
        self.selecting = False
        self.start_point = None
        self.end_point = None
        self.current_frame = None
        self.colors = np.random.randint(0, 255, (50, 3))  # 为不同跟踪器分配颜色

        self.tracker_types = {
            'BOOSTING': cv2.legacy.TrackerBoosting_create,
            'MIL': cv2.legacy.TrackerMIL_create,
            'KCF': cv2.legacy.TrackerKCF_create,
            'TLD': cv2.legacy.TrackerTLD_create,
            'MEDIANFLOW': cv2.legacy.TrackerMedianFlow_create,
            'MOSSE': cv2.legacy.TrackerMOSSE_create,
            'CSRT': cv2.TrackerCSRT_create,
        }

    def mouse_callback(self, event, x, y, flags, param):
        """鼠标回调函数"""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.selecting = True
            self.start_point = (x, y)
            self.end_point = (x, y)

        elif event == cv2.EVENT_MOUSEMOVE:
            if self.selecting:
                self.end_point = (x, y)

        elif event == cv2.EVENT_LBUTTONUP:
            self.selecting = False
            self.end_point = (x, y)

            # 计算边界框
            x1 = min(self.start_point[0], self.end_point[0])
            y1 = min(self.start_point[1], self.end_point[1])
            x2 = max(self.start_point[0], self.end_point[0])
            y2 = max(self.start_point[1], self.end_point[1])

            if abs(x2 - x1) > 10 and abs(y2 - y1) > 10:
                bbox = (x1, y1, x2 - x1, y2 - y1)

                # 创建新的跟踪器
                tracker = self.tracker_types[self.tracker_type]()
                success = tracker.init(self.current_frame, bbox)

                if success:
                    tracker_id = len(self.trackers)
                    self.trackers.append({
                        'tracker': tracker,
                        'bbox': bbox,
                        'id': tracker_id,
                        'active': True,
                        'color': self.colors[tracker_id % 50].tolist()
                    })
                    print(f"添加跟踪器 #{tracker_id}, 区域: {bbox}")

    def draw_selection(self, frame):
        """绘制选择框"""
        if self.selecting and self.start_point and self.end_point:
            cv2.rectangle(frame, self.start_point, self.end_point, (255, 255, 0), 2)
        return frame

    def process_video(self, video_source, output_path=None):
        """处理视频"""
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

        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        # 创建窗口并设置鼠标回调
        window_name = 'Multi-Region Tracker'
        cv2.namedWindow(window_name)  # 移除WINDOW_RESIZABLE参数
        cv2.setMouseCallback(window_name, self.mouse_callback)

        print("\n多区域跟踪器使用说明:")
        print("1. 用鼠标拖拽选择要跟踪的区域")
        print("2. 可以选择多个区域，每个区域会有不同颜色")
        print("3. 按 'c' 清除所有跟踪器")
        print("4. 按 'q' 或 ESC 退出")
        print("-" * 50)

        frame_count = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1
                self.current_frame = frame.copy()

                # 更新所有跟踪器
                for tracker_info in self.trackers:
                    if tracker_info['active']:
                        success, bbox = tracker_info['tracker'].update(frame)
                        if success:
                            tracker_info['bbox'] = bbox
                            x, y, w, h = [int(v) for v in bbox]
                            color = tracker_info['color']

                            # 绘制跟踪框
                            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

                            # 添加ID标签
                            label = f"ID:{tracker_info['id']}"
                            cv2.putText(frame, label, (x, y - 10),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                        else:
                            tracker_info['active'] = False
                            print(f"跟踪器 #{tracker_info['id']} 在第 {frame_count} 帧失效")

                # 绘制选择框
                frame = self.draw_selection(frame)

                # 添加状态信息
                active_count = sum(1 for t in self.trackers if t['active'])
                cv2.putText(frame, f'Active Trackers: {active_count}', (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                cv2.putText(frame, "Press 'c': Clear | 'q': Quit", (10, height - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

                # 显示视频
                cv2.imshow(window_name, frame)

                # 保存视频
                if output_path:
                    out.write(frame)

                # 处理按键
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    break
                elif key == ord('c'):  # 清除所有跟踪器
                    self.trackers.clear()
                    print("已清除所有跟踪器")

        except KeyboardInterrupt:
            print("\n用户中断")

        finally:
            cap.release()
            if output_path:
                out.release()
            cv2.destroyAllWindows()

            print(f"处理完成! 总共处理了 {frame_count} 帧")


def main():
    # 使用默认配置
    parser = argparse.ArgumentParser(description='手动区域选择跟踪器')
    parser.add_argument('--source', type=str, default=DEFAULT_CONFIG["video_source"],
                        help=f'视频源 (默认: {DEFAULT_CONFIG["video_source"]})')
    parser.add_argument('--output', type=str, default=DEFAULT_CONFIG["output_path"],
                        help=f'输出视频路径 (默认: {DEFAULT_CONFIG["output_path"]})')
    parser.add_argument('--tracker', type=str, default=DEFAULT_CONFIG["tracker_type"],
                        choices=['BOOSTING', 'MIL', 'KCF', 'TLD', 'MEDIANFLOW', 'MOSSE', 'CSRT'],
                        help=f'跟踪算法类型 (默认: {DEFAULT_CONFIG["tracker_type"]})')
    parser.add_argument('--multi', action='store_true', default=DEFAULT_CONFIG["multi_region"],
                        help='启用多区域跟踪模式')

    args = parser.parse_args()

    print("=" * 50)
    print("手动区域跟踪器")
    print("=" * 50)
    print(f"视频源: {args.source}")
    print(f"输出路径: {args.output}")
    print(f"跟踪算法: {args.tracker}")
    print(f"多区域模式: {args.multi}")
    print("=" * 50)

    # 处理视频源参数
    if args.source.isdigit():
        video_source = int(args.source)
    else:
        video_source = args.source
        if not Path(video_source).exists():
            print(f"错误: 视频文件不存在 {video_source}")
            print("请修改代码顶部的 DEFAULT_CONFIG 中的 video_source 路径")
            return

    # 创建跟踪器
    if args.multi:
        tracker = MultiRegionTracker(args.tracker)
        print(f"启动多区域跟踪器，使用 {args.tracker} 算法")
    else:
        tracker = ManualRegionTracker(args.tracker)
        print(f"启动单区域跟踪器，使用 {args.tracker} 算法")

    # 开始跟踪
    tracker.process_video(video_source, args.output)


if __name__ == '__main__':
    main()