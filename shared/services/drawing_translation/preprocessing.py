"""
Image Preprocessing Service

Provides advanced image preprocessing for technical drawings and documents.
Optimized for OCR accuracy on engineering drawings with various text orientations.
"""

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

import cv2
import numpy as np
from skimage import filters, morphology, transform
from skimage.color import rgb2gray
from skimage.util import img_as_ubyte

logger = logging.getLogger(__name__)


class PreprocessingLevel(str, Enum):
    """Preprocessing intensity levels."""
    NONE = "none"
    LIGHT = "light"      # Basic cleanup
    STANDARD = "standard"  # Default for most documents
    AGGRESSIVE = "aggressive"  # For low-quality scans


@dataclass
class PreprocessingConfig:
    """Configuration for image preprocessing pipeline."""
    
    # General settings
    level: PreprocessingLevel = PreprocessingLevel.STANDARD
    target_dpi: int = 300
    
    # DPI / Size normalization
    apply_dpi_normalization: bool = True
    target_min_side: int = 2500  # Scale so smallest side >= this value
    
    # Grayscale & contrast
    apply_grayscale: bool = True
    apply_clahe: bool = False  # Disabled for tiling pipeline
    clahe_clip_limit: float = 2.0
    clahe_tile_size: int = 8
    
    # Noise reduction
    apply_denoise: bool = True
    denoise_strength: int = 6  # Light denoise for tile pipeline
    
    # Binarization
    apply_binarization: bool = False
    binarization_method: str = "adaptive"  # "adaptive", "otsu", "sauvola"
    
    # Deskew - DISABLED for large images (will be handled per-tile if needed)
    apply_deskew: bool = False
    deskew_angle_threshold: float = 0.5  # Only deskew if angle > threshold
    
    # Morphological operations
    apply_morphology: bool = False
    morphology_kernel_size: int = 1


class ImagePreprocessor:
    """
    Image preprocessing pipeline for OCR optimization.
    
    Pipeline steps (in order):
    1. Color space conversion (to grayscale if needed)
    2. Noise reduction (bilateral filter / fastNlMeansDenoising)
    3. Contrast enhancement (CLAHE)
    4. Deskew correction
    5. Optional binarization
    6. Optional morphological operations
    """
    
    def __init__(self, config: Optional[PreprocessingConfig] = None):
        """Initialize preprocessor with configuration."""
        self.config = config or PreprocessingConfig()
        logger.info(f"ImagePreprocessor initialized with level: {self.config.level}")
    
    def normalize_dpi(self, image: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Scale image so that the smallest side is at least target_min_side pixels.
        This ensures text is large enough for OCR to detect.
        
        Args:
            image: Input image
            
        Returns:
            Tuple of (scaled image, scale factor)
        """
        h, w = image.shape[:2]
        min_side = min(h, w)
        
        if min_side >= self.config.target_min_side:
            return image, 1.0
        
        scale = self.config.target_min_side / min_side
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        logger.info(f"Normalizing DPI: {w}x{h} -> {new_w}x{new_h} (scale={scale:.2f})")
        
        scaled = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        return scaled, scale
    
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Apply full preprocessing pipeline to image.
        
        Args:
            image: Input image as numpy array (BGR or RGB)
            
        Returns:
            Preprocessed image as numpy array
        """
        if self.config.level == PreprocessingLevel.NONE:
            return image
        
        logger.debug(f"Starting preprocessing, input shape: {image.shape}")
        
        # Store original for fallback
        original = image.copy()
        
        try:
            # Step 0: DPI normalization (scale up small images)
            if self.config.apply_dpi_normalization:
                image, _ = self.normalize_dpi(image)
            
            # Step 1: Convert to grayscale if needed
            if self.config.apply_grayscale and len(image.shape) == 3:
                image = self._to_grayscale(image)
            
            # Step 2: Noise reduction (light)
            if self.config.apply_denoise:
                image = self._denoise(image)
            
            # Step 3: Contrast enhancement (CLAHE) - disabled by default for tiling
            if self.config.apply_clahe:
                image = self._apply_clahe(image)
            
            # Step 4: Deskew correction - disabled for large images
            if self.config.apply_deskew:
                image = self._deskew(image)
            
            # Step 5: Binarization (optional, for very noisy images)
            if self.config.apply_binarization:
                image = self._binarize(image)
            
            # Step 6: Morphological operations (optional)
            if self.config.apply_morphology:
                image = self._apply_morphology(image)
            
            logger.debug(f"Preprocessing complete, output shape: {image.shape}")
            return image
            
        except Exception as e:
            logger.warning(f"Preprocessing failed: {e}, returning original image")
            return original
    
    def _to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """Convert image to grayscale."""
        if len(image.shape) == 2:
            return image
        
        if image.shape[2] == 4:
            # RGBA to RGB first
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
        
        # Use OpenCV for speed (assumes BGR input from cv2.imread)
        # If input is RGB, result is still acceptable for OCR
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return gray
    
    def _denoise(self, image: np.ndarray) -> np.ndarray:
        """Apply noise reduction."""
        if len(image.shape) == 2:
            # Grayscale
            return cv2.fastNlMeansDenoising(
                image, 
                h=self.config.denoise_strength,
                templateWindowSize=7,
                searchWindowSize=21
            )
        else:
            # Color
            return cv2.fastNlMeansDenoisingColored(
                image,
                h=self.config.denoise_strength,
                hForColorComponents=self.config.denoise_strength,
                templateWindowSize=7,
                searchWindowSize=21
            )
    
    def _apply_clahe(self, image: np.ndarray) -> np.ndarray:
        """Apply Contrast Limited Adaptive Histogram Equalization."""
        # Ensure grayscale for CLAHE
        if len(image.shape) == 3:
            image = self._to_grayscale(image)
        
        clahe = cv2.createCLAHE(
            clipLimit=self.config.clahe_clip_limit,
            tileGridSize=(self.config.clahe_tile_size, self.config.clahe_tile_size)
        )
        return clahe.apply(image)
    
    def _detect_skew_angle(self, image: np.ndarray) -> float:
        """
        Detect skew angle of text in image.
        
        Uses Hough transform to find dominant line angle.
        """
        # Ensure grayscale
        if len(image.shape) == 3:
            gray = self._to_grayscale(image)
        else:
            gray = image
        
        # Edge detection
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        
        # Hough transform
        lines = cv2.HoughLinesP(
            edges, 
            rho=1, 
            theta=np.pi/180, 
            threshold=100,
            minLineLength=100,
            maxLineGap=10
        )
        
        if lines is None:
            return 0.0
        
        # Calculate angles
        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if x2 - x1 != 0:
                angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
                # Only consider near-horizontal lines
                if abs(angle) < 45:
                    angles.append(angle)
        
        if not angles:
            return 0.0
        
        # Return median angle
        return float(np.median(angles))
    
    def _deskew(self, image: np.ndarray) -> np.ndarray:
        """Correct image skew."""
        angle = self._detect_skew_angle(image)
        
        if abs(angle) < self.config.deskew_angle_threshold:
            logger.debug(f"Skew angle {angle:.2f}Â° below threshold, skipping deskew")
            return image
        
        logger.debug(f"Correcting skew angle: {angle:.2f}Â°")
        
        # Get image dimensions
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        
        # Rotation matrix
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        # Calculate new bounding box size
        cos = np.abs(M[0, 0])
        sin = np.abs(M[0, 1])
        new_w = int(h * sin + w * cos)
        new_h = int(h * cos + w * sin)
        
        # Adjust rotation matrix
        M[0, 2] += (new_w - w) / 2
        M[1, 2] += (new_h - h) / 2
        
        # Rotate
        rotated = cv2.warpAffine(
            image, M, (new_w, new_h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE
        )
        
        return rotated
    
    def _binarize(self, image: np.ndarray) -> np.ndarray:
        """Apply binarization (thresholding)."""
        # Ensure grayscale
        if len(image.shape) == 3:
            image = self._to_grayscale(image)
        
        if self.config.binarization_method == "otsu":
            _, binary = cv2.threshold(
                image, 0, 255, 
                cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
        elif self.config.binarization_method == "sauvola":
            # Sauvola thresholding using skimage
            thresh = filters.threshold_sauvola(image, window_size=25)
            binary = img_as_ubyte(image > thresh)
        else:
            # Adaptive thresholding (default)
            binary = cv2.adaptiveThreshold(
                image, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                blockSize=11,
                C=2
            )
        
        return binary
    
    def _apply_morphology(self, image: np.ndarray) -> np.ndarray:
        """Apply morphological operations to clean up image."""
        kernel_size = self.config.morphology_kernel_size
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, 
            (kernel_size, kernel_size)
        )
        
        # Opening (erosion followed by dilation) to remove noise
        opened = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
        
        # Closing (dilation followed by erosion) to fill gaps
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
        
        return closed


def get_preprocessor(level: PreprocessingLevel = PreprocessingLevel.STANDARD) -> ImagePreprocessor:
    """
    Get preprocessor instance with specified level.
    
    Args:
        level: Preprocessing intensity level
        
    Returns:
        Configured ImagePreprocessor instance
    """
    config = PreprocessingConfig(level=level)
    
    # Adjust config based on level
    if level == PreprocessingLevel.LIGHT:
        config.apply_denoise = False
        config.apply_deskew = False
        config.apply_binarization = False
    elif level == PreprocessingLevel.AGGRESSIVE:
        config.clahe_clip_limit = 3.0
        config.denoise_strength = 15
        config.apply_binarization = True
        config.apply_morphology = True
    
    return ImagePreprocessor(config)

