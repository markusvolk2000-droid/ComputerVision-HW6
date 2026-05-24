#!/usr/bin/env python3
"""
Neural Stereo Vision Processor
Based on Lecture 7: 3D Reconstruction (2026)
Supports: IGEV-Stereo, FoundationStereo
Slides 30-35
"""

import cv2
import numpy as np
import torch
import argparse
import os
import sys
from pathlib import Path
from typing import Tuple, Optional


class NeuralStereoModel:
    """Wrapper for neural stereo matching models"""
    
    def __init__(self, model_name: str = 'igev', device: str = 'auto'):
        self.model_name = model_name.lower()
        
        # Device selection
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"Using device: {self.device}")
        
        # Load model
        if self.model_name == 'igev':
            self._load_igev()
        elif self.model_name == 'foundation':
            self._load_foundation_stereo()
        else:
            raise ValueError(f"Unknown model: {model_name}")
    
    def _load_igev(self):
        """Load IGEV-Stereo model (Slides 33-35)"""
        print("⏳ Loading IGEV-Stereo model...")
        
        try:
            # Add IGEV to path
            igev_path = Path('igev')
            if not igev_path.exists():
                print("IGEV directory not found. Run install script first!")
                sys.exit(1)
            
            sys.path.insert(0, str(igev_path))
            from core.igev_stereo import IGEV_Stereo
            
            # Load pretrained model
            self.model = IGEV_Stereo.from_pretrained('igev-plus')
            self.model.to(self.device)
            self.model.eval()
            
            self.max_disp = 192  # IGEV default
            print("IGEV-Stereo loaded successfully")
            print(f"   Max disparity: {self.max_disp}")
            
        except ImportError as e:
            print(f"Failed to import IGEV: {e}")
            print("💡 Make sure you ran the installation script")
            sys.exit(1)
    
    def _load_foundation_stereo(self):
        """Load FoundationStereo model (Slide 32)"""
        print("⏳ Loading FoundationStereo model...")
        
        try:
            sys.path.insert(0, 'FoundationStereo')
            from models.foundation_stereo import FoundationStereo
            
            self.model = FoundationStereo.from_pretrained('foundation-stereo')
            self.model.to(self.device)
            self.model.eval()
            
            self.max_disp = 384
            print("FoundationStereo loaded successfully")
            
        except Exception as e:
            print(f"Failed to load FoundationStereo: {e}")
            print("Try using IGEV instead: -m igev")
            sys.exit(1)
    
    @torch.no_grad()
    def predict(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """
        Predict disparity map from stereo pair
        
        Args:
            left: Left image (H, W, 3)
            right: Right image (H, W, 3)
        
        Returns:
            disparity: Disparity map (H, W)
        """
        # Preprocess
        left_tensor = self._preprocess(left)
        right_tensor = self._preprocess(right)
        
        # Inference
        if self.model_name == 'igev':
            disparity = self._infer_igev(left_tensor, right_tensor)
        else:
            disparity = self._infer_generic(left_tensor, right_tensor)
        
        return disparity
    
    def _preprocess(self, img: np.ndarray) -> torch.Tensor:
        """Preprocess image for neural network"""
        # Convert BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Normalize to [0, 1]
        img = img.astype(np.float32) / 255.0
        
        # Convert to tensor (C, H, W)
        img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
        
        return img.to(self.device)
    
    def _infer_igev(self, left: torch.Tensor, right: torch.Tensor) -> np.ndarray:
        """IGEVStereo inference"""
        # Pad to be divisible by 32
        h, w = left.shape[2:]
        pad_h = (32 - h % 32) % 32
        pad_w = (32 - w % 32) % 32
        
        left_padded = torch.nn.functional.pad(left, (0, pad_w, 0, pad_h))
        right_padded = torch.nn.functional.pad(right, (0, pad_w, 0, pad_h))
        
        # Forward pass
        disp = self.model(left_padded, right_padded)
        
        # Remove padding and convert to numpy
        disp = disp[:, :, :h, :w].squeeze().cpu().numpy()
        
        return disp
    
    def _infer_generic(self, left: torch.Tensor, right: torch.Tensor) -> np.ndarray:
        """Generic inference for other models"""
        disp = self.model(left, right)
        return disp.squeeze().cpu().numpy()


class NeuralStereoProcessor:
    """Process stereo video using neural networks"""
    
    def __init__(self, model_name: str = 'igev', device: str = 'auto',
                 focal: float = 800.0, baseline: float = 0.12):
        self.model = NeuralStereoModel(model_name, device)
        self.focal = focal
        self.baseline = baseline
    
    def split_stereo_frame(self, frame: np.ndarray, stereo_format: str) -> Tuple[np.ndarray, np.ndarray]:
        """Split stereo frame into left and right views"""
        h, w = frame.shape[:2]
        
        if stereo_format.lower() == 'sbs':
            return frame[:, :w//2].copy(), frame[:, w//2:].copy()
        elif stereo_format.lower() == 'tb':
            return frame[:h//2].copy(), frame[h//2:].copy()
        else:
            raise ValueError(f"Unsupported format: {stereo_format}")
    
    def disparity_to_depth(self, disparity: np.ndarray) -> np.ndarray:
        """Convert disparity to depth: Z = (f * B) / d"""
        # Avoid division by zero
        disparity = np.where(disparity <= 0, 1e-6, disparity)
        depth = (self.focal * self.baseline) / disparity
        return depth
    
    def process_video(self, input_path: str, output_path: str, 
                     stereo_format: str = 'sbs', show_progress: bool = True):
        """Process stereo video file"""
        
        # Open video
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {input_path}")
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"📹 Input: {width}x{height} @ {fps:.2f} FPS")
        
        # Create output writer
        # Use MJPG codec for better compatibility
        fourcc = cv2.VideoWriter_fourcc(*'MJPG')
        output_width = width * 2  # Original + Disparity + Depth
        out = cv2.VideoWriter(output_path, fourcc, fps, (output_width, height))
        
        if not out.isOpened():
            raise RuntimeError("Failed to initialize VideoWriter")
        
        frame_idx = 0
        print(f"Processing with {self.model.model_name.upper()}...")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Split stereo frame
            left, right = self.split_stereo_frame(frame, stereo_format)
            
            # Predict disparity
            disparity = self.model.predict(left, right)
            
            # Convert to depth
            depth = self.disparity_to_depth(disparity)
            
            # Visualize
            disp_vis = self._visualize_disparity(disparity)
            depth_vis = self._visualize_depth(depth)
            
            # Combine: Original | Disparity | Depth
            result = np.hstack((frame, disp_vis, depth_vis))
            
            # Write frame
            out.write(result)
            
            frame_idx += 1
            if show_progress and frame_idx % 10 == 0:
                print(f"  Frames processed: {frame_idx}")
        
        # Cleanup
        cap.release()
        out.release()
        
        print(f"Result saved to: {output_path}")
        print(f"   Total frames: {frame_idx}")
    
    def _visualize_disparity(self, disparity: np.ndarray) -> np.ndarray:
        """Visualize disparity map"""
        # Normalize to 0-255
        disp_norm = cv2.normalize(
            disparity, None, 
            alpha=0, beta=255, 
            norm_type=cv2.NORM_MINMAX, 
            dtype=cv2.CV_8U
        )
        
        # Apply colormap
        disp_color = cv2.applyColorMap(disp_norm, cv2.COLORMAP_INFERNO)
        
        return disp_color
    
    def _visualize_depth(self, depth: np.ndarray) -> np.ndarray:
        """Visualize depth map"""
        # Clip extreme values
        depth = np.clip(depth, 0, depth.max() * 0.95)
        
        # Normalize
        depth_norm = cv2.normalize(
            depth, None,
            alpha=0, beta=255,
            norm_type=cv2.NORM_MINMAX,
            dtype=cv2.CV_8U
        )
        
        # Apply colormap (PLASMA for depth)
        depth_color = cv2.applyColorMap(depth_norm, cv2.COLORMAP_PLASMA)
        
        return depth_color


def main():
    parser = argparse.ArgumentParser(
        description="Neural Stereo Vision Processor (Lecture 7, Slides 30-35)"
    )
    parser.add_argument("-i", "--input", required=True, 
                       help="Input stereo video (SBS or TB format)")
    parser.add_argument("-o", "--output", default="neural_result.avi",
                       help="Output video path")
    parser.add_argument("-m", "--model", choices=["igev", "foundation"], 
                       default="igev", help="Neural model to use")
    parser.add_argument("-f", "--format", choices=["sbs", "tb"], 
                       default="sbs", help="Stereo format")
    parser.add_argument("--focal", type=float, default=800.0,
                       help="Focal length in pixels")
    parser.add_argument("--baseline", type=float, default=0.12,
                       help="Baseline distance in meters")
    parser.add_argument("--device", default="auto",
                       help="Device: cpu, cuda, or auto")
    
    args = parser.parse_args()
    
    # Check if input file exists
    if not os.path.exists(args.input):
        print(f"Input file not found: {args.input}")
        print(f"Current directory: {os.getcwd()}")
        return
    
    try:
        # Create processor
        processor = NeuralStereoProcessor(
            model_name=args.model,
            device=args.device,
            focal=args.focal,
            baseline=args.baseline
        )
        
        # Process video
        processor.process_video(
            input_path=args.input,
            output_path=args.output,
            stereo_format=args.format
        )
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()