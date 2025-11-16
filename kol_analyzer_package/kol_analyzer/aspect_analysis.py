"""
Aspect-Based Sentiment Analysis Module
"""

import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from pathlib import Path
from typing import Dict


class MultiAspectSentimentModel(nn.Module):
    """Multi-Aspect Sentiment Model"""
    
    def __init__(self, model_name, num_aspects, num_classes, dropout=0.3):
        super(MultiAspectSentimentModel, self).__init__()
        
        self.backbone = AutoModel.from_pretrained(model_name)
        hidden_size = self.backbone.config.hidden_size
        
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)
        
        # Use aspect_classifiers to match saved model weights
        # Architecture: hidden_size -> 384 -> 4 classes (matching checkpoint)
        self.aspect_classifiers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, 384),
                nn.LayerNorm(384),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(384, num_classes)
            )
            for _ in range(num_aspects)
        ])
    
    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]
        cls_output = self.layer_norm(cls_output)
        cls_output = self.dropout(cls_output)
        
        aspect_logits = []
        for classifier in self.aspect_classifiers:
            logits = classifier(cls_output)
            aspect_logits.append(logits)
        
        aspect_logits = torch.stack(aspect_logits, dim=1)
        return aspect_logits


class AspectAnalyzer:
    """Aspect-Based Sentiment Analyzer"""
    
    ASPECT_COLUMNS = [
        'Personality', 'Professionalism', 'Content Quality',
        'Authenticity', 'Influence', 'Appearance',
        'Reputation', 'Connection'
    ]
    
    LABEL_NAMES = {0: 'Negative', 1: 'Positive', 2: 'Neutral'}
    
    def __init__(self, model_path: str, device: torch.device, verbose: bool = False):
        """
        Initialize Aspect Analyzer
        
        Args:
            model_path: Path to trained model (.pt)
            device: torch.device
            verbose: Print messages
        """
        self.device = device
        self.verbose = verbose
        
        # Load config
        config_path = Path(model_path).parent / "config.json"
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        self.model_name = self.config['model_name']
        self.max_length = self.config['max_length']
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        
        # Load model
        num_aspects = len(self.ASPECT_COLUMNS)
        num_classes = 4  # Match checkpoint (4 classes trained)
        
        self.model = MultiAspectSentimentModel(
            model_name=self.model_name,
            num_aspects=num_aspects,
            num_classes=num_classes,
            dropout=self.config.get('dropout_rate', 0.3)
        )
        
        # Load weights
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        self.aspect_columns = self.ASPECT_COLUMNS
    
    def analyze(self, text: str) -> Dict:
        """
        Analyze aspect sentiments
        
        Args:
            text: Input text
        
        Returns:
            Dict of aspect predictions
        """
        # Tokenize
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        # Predict
        with torch.no_grad():
            logits = self.model(input_ids, attention_mask)
            probs = F.softmax(logits, dim=-1)
            preds = torch.argmax(logits, dim=-1)
        
        # Format results
        results = {}
        for i, aspect in enumerate(self.aspect_columns):
            pred_label = preds[0, i].item()
            pred_probs = probs[0, i].cpu().numpy()
            
            results[aspect] = {
                'prediction': self.LABEL_NAMES[pred_label],
                'confidence': float(pred_probs[pred_label]),
                'probabilities': {
                    'Negative': float(pred_probs[0]),
                    'Positive': float(pred_probs[1]),
                    'Neutral': float(pred_probs[2])
                }
            }
        
        return results
