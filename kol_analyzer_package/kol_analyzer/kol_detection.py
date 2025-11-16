"""
KOL Detection Module
"""

import re
import json
import requests
import numpy as np
from typing import List, Dict, Optional
import spacy
from sentence_transformers import SentenceTransformer
import faiss


class KOLDetector:
    """KOL Entity Detection and Linking"""
    
    # Shared models (singleton)
    _nlp = None
    _bi_encoder = None
    _models_loaded = False
    
    # Config
    WIKI_SEARCH_URL = "https://en.wikipedia.org/w/api.php"
    HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; KOLDetector/1.0)"}
    BI_ENCODER_MODEL = "all-mpnet-base-v2"
    
    def __init__(self, kol_file: str, verbose: bool = False):
        """
        Initialize KOL Detector
        
        Args:
            kol_file: Path to kols.json
            verbose: Print messages
        """
        self.verbose = verbose
        
        # Load models once
        if not self.__class__._models_loaded:
            self.__class__._nlp = spacy.load("en_core_web_trf")
            self.__class__._bi_encoder = SentenceTransformer(self.BI_ENCODER_MODEL)
            self.__class__._models_loaded = True
        
        self.nlp = self.__class__._nlp
        self.bi_encoder = self.__class__._bi_encoder
        
        # Load KOL database
        with open(kol_file, 'r', encoding='utf-8') as f:
            self.kols = json.load(f)
        
        self._build_index()
    
    def _build_index(self):
        """Build FAISS index for KOL matching"""
        # Build name lookup
        self.name_to_kol = {}
        for kol in self.kols:
            name_lower = kol["name"].lower()
            self.name_to_kol[name_lower] = kol
            
            for alias in kol.get("aliases", []):
                alias_lower = alias.lower()
                self.name_to_kol[alias_lower] = kol
        
        # Build FAISS index
        kol_texts = []
        for kol in self.kols:
            name = kol.get("name", "")
            aliases = kol.get("aliases", [])
            desc = kol.get("description", "")
            category = kol.get("category", "")
            
            all_names = " | ".join([name] + aliases)
            text = f"{all_names}. {desc} Category: {category}"
            kol_texts.append(text)
        
        embeddings = self.bi_encoder.encode(
            kol_texts,
            show_progress_bar=False,
            convert_to_numpy=True
        )
        faiss.normalize_L2(embeddings)
        
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        self.kol_texts = kol_texts
    
    def detect(self, text: str) -> List[Dict]:
        """
        Detect KOLs in text
        
        Args:
            text: Input text
        
        Returns:
            List of detected KOLs with metadata
        """
        # Clean text
        cleaned_text = self._clean_text(text)
        
        # Extract person entities
        doc = self.nlp(cleaned_text)
        mentions = [ent.text for ent in doc.ents if ent.label_ == "PERSON"]
        
        results = []
        for mention in mentions:
            # Try exact match first
            mention_lower = mention.lower()
            if mention_lower in self.name_to_kol:
                kol = self.name_to_kol[mention_lower]
                results.append({
                    "mention": mention,
                    "kol_id": kol["id"],
                    "kol_name": kol["name"],
                    "confidence": 0.95,
                    "method": "direct_match"
                })
            else:
                # Try semantic search
                mention_emb = self.bi_encoder.encode([mention], convert_to_numpy=True)
                faiss.normalize_L2(mention_emb)
                
                D, I = self.index.search(mention_emb, k=5)
                
                if D[0][0] > 0.65:  # Threshold
                    kol = self.kols[I[0][0]]
                    results.append({
                        "mention": mention,
                        "kol_id": kol["id"],
                        "kol_name": kol["name"],
                        "confidence": float(D[0][0]),
                        "method": "semantic_match"
                    })
        
        return results
    
    def _clean_text(self, text: str) -> str:
        """Remove emojis and special chars"""
        emoji_pattern = re.compile(
            "["
            "\U0001F600-\U0001F64F"
            "\U0001F300-\U0001F5FF"
            "\U0001F680-\U0001F6FF"
            "\U0001F1E0-\U0001F1FF"
            "]+",
            flags=re.UNICODE
        )
        text = emoji_pattern.sub(r' ', text)
        text = re.sub(r'[^\w\s\.\,\!\?\-\']', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
