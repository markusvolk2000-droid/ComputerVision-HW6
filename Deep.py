#!/usr/bin/env python3


import cv2
import numpy as np
import torch
import argparse
import os
from typing import Tuple, Optional, Dict
from pathlib import Path


class StereoRectifier:
    """Модуль ректификации стереопары"""
    def __init__(self, K1, D1, K2, D2, R, T, image_size, alpha=0.5):
        self.K1, self.D1, self.K2, self.D2 = K1, D1, K2, D2
        self.R, self.T = R, T
        self.image_size = tuple(image_size)
        self.alpha = alpha

        # Вычисляем матрицы поворота и проекции
        self.R1, self.R2, self.P1, self.P2, self.Q, self.roi1, self.roi2 = cv2.stereoRectify(
            K1, D1, K2, D2, self.image_size, R, T, alpha=self.alpha
        )
        # Создаём карты перепроецирования
        self.map1x, self.map1y = cv2.initUndistortRectifyMap(
            K1, D1, self.R1, self.P1, self.image_size, cv2.CV_32FC1
        )
        self.map2x, self.map2y = cv2.initUndistortRectifyMap(
            K2, D2, self.R2, self.P2, self.image_size, cv2.CV_32FC1
        )

    def rectify(self, left: np.ndarray, right: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Применяет ректификацию к кадрам"""
        rect_l = cv2.remap(left, self.map1x, self.map1y, cv2.INTER_LINEAR)
        rect_r = cv2.remap(right, self.map2x, self.map2y, cv2.INTER_LINEAR)
        return rect_l, rect_r


class StereoProcessor:
    def __init__(self, method: str = 'classical', device: str = 'auto',
                 calibration: Optional[Dict] = None):
        self.method = method.lower()
        
        # Исправленная логика определения устройства
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.rectifier = None
        self.neural_model = None

        # Инициализация ректификации, если переданы параметры калибровки
        if calibration:
            self.rectifier = StereoRectifier(**calibration)
            print("Модуль ректификации инициализирован")

        if self.method == 'classical':
            self._init_classical()
        elif self.method == 'neural':
            self._init_neural()

    def _init_classical(self):
        """SGBM с параметрами"""
        window_size = 5
        min_disp = 0
        num_disp = 128 - min_disp  # Должно делиться на 16
        self.sgbm = cv2.StereoSGBM_create(
            minDisparity=min_disp,
            numDisparities=num_disp,
            blockSize=window_size,
            P1=8 * 3 * window_size ** 2,   # Сглаживание в гладких областях
            P2=32 * 3 * window_size ** 2,  # Штраф за разрывы
            disp12MaxDiff=1,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=32,
            preFilterCap=63,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
        )
        print("SGBM инициализирован")

    def _init_neural(self):
        """Заглушка под IGEV-Stereo / FoundationStereo"""
        print("Подготовка нейросетевого модуля...")
        self.neural_model = None
        print("Для реальной работы подключить репозиторий IGEV/FoundationStereo")

    def compute_disparity(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Основной метод сопоставления"""
        if self.rectifier:
            left, right = self.rectifier.rectify(left, right)

        gray_l = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

        if self.method == 'classical':
            disp = self.sgbm.compute(gray_l, gray_r)
            # Нормализация
            disp_vis = cv2.normalize(
                disp, None, alpha=0, beta=255, 
                norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U
            )
        else:
            disp_vis = self._compute_neural_disparity(left, right)

        return disp_vis

    def _compute_neural_disparity(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Демо-реализация под архитектуру"""
        print("⏳ Имитация нейросетевого inference")
        gray_l = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
        disp = self.sgbm.compute(gray_l, gray_r)
        return cv2.normalize(disp, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    def disparity_to_depth(self, disp: np.ndarray, focal: float, baseline: float) -> np.ndarray:
        """Конвертация диспаритета в метрическую глубину: Z = (f * B) / d"""
        disp_scaled = disp.astype(np.float32) / 16.0
        disp_scaled[disp_scaled <= 0] = 1e-6
        depth = (focal * baseline) / disp_scaled
        return depth

    def split_stereo_frame(self, frame: np.ndarray, stereo_format: str) -> Tuple[np.ndarray, np.ndarray]:
        h, w = frame.shape[:2]
        if stereo_format.lower() == 'sbs':
            return frame[:, :w//2], frame[:, w//2:]
        elif stereo_format.lower() == 'tb':
            return frame[:h//2, :], frame[h//2:, :]
        else:
            raise ValueError(f"Формат {stereo_format} не поддерживается. Используйте sbs или tb.")

    def process_video(self, input_path: str, output_path: str, stereo_format: str = 'sbs',
                      focal: float = 800.0, baseline: float = 0.12, show_progress: bool = True):
        """Обработка видео с ИСПРАВЛЕННЫМ кодеком"""
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Не удалось открыть: {input_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # ИСПРАВЛЕНИЕ: Используем MJPG вместо mp4v для лучшей совместимости
        fourcc = cv2.VideoWriter_fourcc(*'MJPG')
        out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
        
        if not out.isOpened():
            raise RuntimeError("Не удалось инициализировать VideoWriter. Попробуйте другой кодек или формат.")

        frame_idx = 0
        print(f"Обработка: {self.method.upper()} | Формат: {stereo_format.upper()}")
        print(f"Кодек: MJPG | FPS: {fps} | Размер: {w}x{h}")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            left, right = self.split_stereo_frame(frame, stereo_format)
            disp = self.compute_disparity(left, right)

            # Визуализация
            disp_colored = cv2.applyColorMap(disp, cv2.COLORMAP_INFERNO)
            depth = self.disparity_to_depth(disp, focal, baseline)
            depth_vis = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            depth_colored = cv2.applyColorMap(depth_vis, cv2.COLORMAP_PLASMA)

            # Горизонтальная сборка: Оригинал | Disparity | Depth
            result = np.hstack((frame, disp_colored, depth_colored))
            
            # Проверка размера перед записью
            if result.shape[1] != w or result.shape[0] != h:
                result = cv2.resize(result, (w, h))
            
            out.write(result)

            frame_idx += 1
            if show_progress and frame_idx % 30 == 0:
                print(f"  Кадров обработано: {frame_idx}")

        cap.release()
        out.release()
        print(f"Результат сохранён: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Стерео-видео процессор (по лекции 7) - FINAL VERSION")
    parser.add_argument("-i", "--input", required=True, help="Путь к SBS/TB видео")
    parser.add_argument("-o", "--output", default="stereo_output.avi", help="Выходной файл (рекомендуется .avi)")
    parser.add_argument("-m", "--method", choices=["classical", "neural"], default="classical")
    parser.add_argument("-f", "--format", choices=["sbs", "tb"], default="sbs")
    parser.add_argument("--focal", type=float, default=800.0, help="Фокусное расстояние (px)")
    parser.add_argument("--baseline", type=float, default=0.12, help="Базовое расстояние (м)")
    parser.add_argument("--calib-json", type=str, help="JSON с K1,D1,K2,D2,R,T")
    parser.add_argument("--device", type=str, default="auto", help="Устройство: cpu, cuda, или auto")
    args = parser.parse_args()

    # Проверка существования файла
    if not os.path.exists(args.input):
        print(f"Файл не найден: {args.input}")
        print(f"Текущая директория: {os.getcwd()}")
        print("Доступные файлы:")
        for f in os.listdir('.'):
            if f.endswith(('.mov', '.mp4', '.avi')):
                print(f"   - {f}")
        return

    calib = None
    if args.calib_json and os.path.exists(args.calib_json):
        import json
        with open(args.calib_json) as f:
            calib = json.load(f)
            for k in ['K1','K2','R','T']:
                calib[k] = np.array(calib[k], dtype=np.float32)
            for k in ['D1','D2']:
                calib[k] = np.array(calib[k], dtype=np.float32)
            calib['image_size'] = (int(calib.get('width', 1920)), int(calib.get('height', 1080)))

    processor = StereoProcessor(method=args.method, calibration=calib, device=args.device)
    processor.process_video(args.input, args.output, args.format, args.focal, args.baseline)


if __name__ == "__main__":
    main()