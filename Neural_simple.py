#!/usr/bin/env python3
"""Simple Neural Stereo using Hugging Face - No manual setup needed!"""

import cv2
import numpy as np
import torch
from transformers import pipeline
from PIL import Image  # Добавляем PIL
import argparse
import os

def process_video(input_path, output_path, stereo_format='sbs'):
    print("🚀 Loading neural depth estimation model...")
    
    # Load model from Hugging Face (auto-downloads)
    device = 0 if torch.cuda.is_available() else -1
    pipe = pipeline(
        "depth-estimation",
        model="Intel/dpt-large",
        device=device
    )
    
    print("✅ Model loaded!")
    
    # Open video
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open: {input_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Create writer
    fourcc = cv2.VideoWriter_fourcc(*'MJPG')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width * 2, height))
    
    frame_idx = 0
    print(f"🎬 Processing with NEURAL NETWORK...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Split stereo frame
        if stereo_format == 'sbs':
            left = frame[:, :width//2]
            right = frame[:, width//2:]
        else:
            left = frame[:height//2]
            right = frame[height//2:]
        
        # ИСПРАВЛЕНИЕ: Convert BGR to RGB and then to PIL Image
        left_rgb = cv2.cvtColor(left, cv2.COLOR_BGR2RGB)
        left_pil = Image.fromarray(left_rgb)
        
        # Predict depth using neural network
        result = pipe(left_pil)  # Передаем PIL Image
        depth = np.array(result["depth"])
        
        # Resize depth to match original size if needed
        if depth.shape != (height, width//2):
            depth = cv2.resize(depth, (width//2, height), interpolation=cv2.INTER_LINEAR)
        
        # Convert depth to disparity (inverse relationship)
        disparity = 1000.0 / (depth.astype(np.float32) + 1e-6)
        disparity = np.clip(disparity, 0, 255).astype(np.uint8)
        
        # Visualize
        disp_color = cv2.applyColorMap(disparity, cv2.COLORMAP_INFERNO)
        depth_color = cv2.applyColorMap(
            cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8),
            cv2.COLORMAP_PLASMA
        )
        
        # Combine: Original | Disparity | Depth
        result_frame = np.hstack((frame, disp_color, depth_color))
        out.write(result_frame)
        
        frame_idx += 1
        if frame_idx % 10 == 0:
            print(f"  Frames processed: {frame_idx}")
    
    cap.release()
    out.release()
    print(f"✅ Result saved to: {output_path}")
    print(f"   Total frames: {frame_idx}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Neural Stereo Vision - Simple Version")
    parser.add_argument("-i", "--input", required=True, help="Input stereo video")
    parser.add_argument("-o", "--output", default="neural_result.avi", help="Output video")
    parser.add_argument("-f", "--format", choices=["sbs", "tb"], default="sbs", help="Stereo format")
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"❌ File not found: {args.input}")
        exit(1)
    
    process_video(args.input, args.output, args.format)