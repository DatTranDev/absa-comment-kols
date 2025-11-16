"""
KOL Analyzer - Main Interface
Single unified interface for both KOL detection and Aspect analysis
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Optional
from pathlib import Path
import logging

from .kol_detection import KOLDetector
from .aspect_analysis import AspectAnalyzer


class KOLAnalyzer:
    """
    Unified KOL Analyzer
    Combines KOL detection + Aspect sentiment analysis
    
    Usage:
        # Initialize once
        analyzer = KOLAnalyzer()
        
        # Use many times
        result = analyzer.analyze("Elon Musk is amazing!")
    """
    
    def __init__(
        self,
        kol_model_path: Optional[str] = None,
        aspect_model_path: Optional[str] = None,
        device: Optional[str] = None,
        verbose: bool = False
    ):
        """
        Initialize KOL Analyzer
        
        Args:
            kol_model_path: Path to KOL database (kols.json). If None, uses bundled version
            aspect_model_path: Path to aspect model (.pt). If None, uses bundled version
            device: 'cpu' or 'cuda'. Auto-detect if None
            verbose: Print loading messages
        """
        self.verbose = verbose
        self._setup_logging()
        
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        if verbose:
            self.logger.info(f"Using device: {self.device}")
        
        # Get default paths if not provided
        if kol_model_path is None:
            kol_model_path = self._get_bundled_path("kol_data/kols.json")
        
        if aspect_model_path is None:
            aspect_model_path = self._get_bundled_path("aspect_model/best_model.pt")
        
        # Initialize components
        if verbose:
            self.logger.info("Loading KOL Detector...")
        self.kol_detector = KOLDetector(kol_model_path, verbose=False)
        
        if verbose:
            self.logger.info("Loading Aspect Analyzer...")
        self.aspect_analyzer = AspectAnalyzer(aspect_model_path, self.device, verbose=False)
        
        if verbose:
            self.logger.info("✅ KOL Analyzer ready!")
    
    def _setup_logging(self):
        """Setup logger"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger("KOLAnalyzer")
    
    def _get_bundled_path(self, relative_path: str) -> str:
        """Get path to bundled model files"""
        package_dir = Path(__file__).parent
        return str(package_dir / relative_path)
    
    def analyze(self, text: str) -> Dict:
        """
        Analyze text for KOLs and aspects
        
        Args:
            text: Input text
        
        Returns:
            {
                "text": str,
                "kols": [{"mention": str, "kol_id": str, "kol_name": str, ...}],
                "aspects": {"aspect_name": {"prediction": str, "confidence": float, ...}}
            }
        """
        # 1. Detect KOLs
        kol_results = self.kol_detector.detect(text)
        
        # 2. Analyze aspects
        aspect_results = self.aspect_analyzer.analyze(text)
        
        return {
            "text": text,
            "kols": kol_results,
            "aspects": aspect_results
        }
    
    def analyze_batch(self, texts: List[str]) -> List[Dict]:
        """
        Analyze batch of texts
        
        Args:
            texts: List of texts
        
        Returns:
            List of analysis results
        """
        return [self.analyze(text) for text in texts]
    
    def get_model_info(self) -> Dict:
        """Get information about loaded models"""
        return {
            "version": "1.0.0",
            "device": str(self.aspect_analyzer.device),
            "num_kols": len(self.kol_detector.kols),
            "aspects": list(self.aspect_analyzer.aspect_columns),
            "kol_detector": {
                "kol_count": len(self.kol_detector.kols),
                "has_nlp": self.kol_detector.nlp is not None
            },
            "aspect_analyzer": {
                "model_name": self.aspect_analyzer.model_name,
                "num_aspects": len(self.aspect_analyzer.aspect_columns),
                "device": str(self.aspect_analyzer.device)
            }
        }
