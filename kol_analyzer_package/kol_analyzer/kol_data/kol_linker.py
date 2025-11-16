"""
KOL Entity Linker - Optimized Module

Usage:
    from kol_linker import KOLEntityLinker
    
    # Khởi tạo 1 lần - models được cache
    linker = KOLEntityLinker(kol_file="kols.json")
    
    # Dùng nhiều lần - KHÔNG load lại model
    result1 = linker.link("Elon launched a rocket.")
    result2 = linker.link("Taylor released an album.")
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import re
import json
import requests
import numpy as np
from typing import List, Dict, Optional, Union
import spacy
from sentence_transformers import SentenceTransformer
import faiss


class KOLEntityLinker:
    """
    Entity Linker với model caching - Models chỉ load 1 lần
    
    Example:
        linker = KOLEntityLinker(kol_file="kols.json")
        result = linker.link("Elon launched a rocket.")
    """
    
    # Shared models (load 1 lần cho tất cả instances)
    _nlp = None
    _bi_encoder = None
    _models_loaded = False
    
    # Config
    WIKI_SEARCH_URL = "https://en.wikipedia.org/w/api.php"
    HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; EntityLinker/1.0)"}
    BI_ENCODER_MODEL = "all-mpnet-base-v2"
    
    KOL_DIRECT_THRESHOLD = 0.65
    KOL_WIKI_REMAP_THRESHOLD = 0.70
    TOP_K_KOL = 5
    TOP_K_WIKI = 5
    
    def __init__(
        self, 
        kol_file: Optional[str] = None,
        kol_data: Optional[List[Dict]] = None,
        spacy_model: str = "en_core_web_trf",
        verbose: bool = False
    ):
        """
        Initialize KOL Entity Linker
        
        Args:
            kol_file: Path to KOL JSON file
            kol_data: KOL data as list (alternative to kol_file)
            spacy_model: Spacy model name
            verbose: Print loading messages
        """
        self.verbose = verbose
        
        # Load models chỉ 1 lần (shared across instances)
        if not self.__class__._models_loaded:
            self.__class__._nlp = spacy.load(spacy_model)
            self.__class__._bi_encoder = SentenceTransformer(self.BI_ENCODER_MODEL)
            self.__class__._models_loaded = True
        
        # Use shared models
        self.nlp = self.__class__._nlp
        self.bi_encoder = self.__class__._bi_encoder
        
        # Initialize caches
        self._wiki_search_cache: Dict[str, List] = {}
        self._wiki_extract_cache: Dict[str, str] = {}
        
        # Load KOL database
        if kol_file:
            with open(kol_file, 'r', encoding='utf-8') as f:
                kol_data = json.load(f)
        elif kol_data is None:
            raise ValueError("Must provide either kol_file or kol_data")
        
        # Build KOL knowledge base
        self._build_kol_kb(kol_data)
        
        if verbose:
            print(f"✓ KOL Entity Linker ready: {len(kol_data)} KOLs loaded")
    
    def update_kols(
        self,
        kol_file: Optional[str] = None,
        kol_data: Optional[List[Dict]] = None
    ):
        """
        Update KOL database without reloading models
        
        Args:
            kol_file: New KOL JSON file
            kol_data: New KOL data
        """
        if kol_file:
            with open(kol_file, 'r', encoding='utf-8') as f:
                kol_data = json.load(f)
        elif kol_data is None:
            raise ValueError("Must provide either kol_file or kol_data")
        
        self._build_kol_kb(kol_data)
    
    def link(
        self, 
        text: str
    ) -> List[Dict]:
        """
        Link entities trong text
        
        Args:
            text: Input text
        
        Returns:
            List of {cleaned_text, mention, kol_id, kol_name, confidence, method}
        
        Example:
            >>> linker.link("Elon launched a rocket")
            [{'cleaned_text': '...', 'mention': 'Elon', 'kol_id': 'kol_001', ...}]
        """
        cleaned_text = self._clean_text(text)
        mentions = self._extract_persons(cleaned_text)
        
        linked_results = []
        for mention in mentions:
            result = self._link_mention(mention)
            linked_results.append(result)
        
        return [{
            "cleaned_text": cleaned_text,
            "mention": r["mention"]["text"],
            "original_text": r["mention"]["original_text"],
            "kol_id": r["linked_kol"]["id"] if r["linked_kol"] else None,
            "kol_name": r["linked_kol"]["name"] if r["linked_kol"] else None,
            "confidence": r["confidence"],
            "method": r["method"]
        } for r in linked_results]
    
    # ========== PRIVATE METHODS ==========
    
    def _build_kol_kb(self, kol_data: List[Dict]):
        """Build KOL knowledge base and FAISS index"""
        self.kols = kol_data
        
        # Build name index for exact matching
        self.name_to_kol = {}
        for kol in self.kols:
            name_lower = kol["name"].lower()
            self.name_to_kol[name_lower] = kol
            
            for alias in kol.get("aliases", []):
                alias_lower = alias.lower()
                self.name_to_kol[alias_lower] = kol
        
        # Create text representations
        kol_texts = []
        for kol in self.kols:
            name = kol.get("name", "")
            aliases = kol.get("aliases", [])
            desc = kol.get("description", "")
            category = kol.get("category", "")
            
            all_names = " | ".join([name] + aliases)
            text = f"{all_names}. {desc} Category: {category}"
            kol_texts.append(text)
        
        # Build FAISS index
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
    
    def _clean_text(self, text: str) -> str:
        """Clean text: remove emojis, special chars"""
        emoji_pattern = re.compile(
            "["
            "\U0001F600-\U0001F64F"
            "\U0001F300-\U0001F5FF"
            "\U0001F680-\U0001F6FF"
            "\U0001F1E0-\U0001F1FF"
            "\U00002702-\U000027B0"
            "\U000024C2-\U0001F251"
            "\U0001F900-\U0001F9FF"
            "\U0001FA00-\U0001FAFF"
            "]+", 
            flags=re.UNICODE
        )
        text = emoji_pattern.sub(' ', text)
        text = re.sub(r'[\x00-\x1F\x7F-\x9F]', '', text)
        text = text.replace('\u2018', "'").replace('\u2019', "'")
        text = text.replace('\u201c', '"').replace('\u201d', '"')
        text = text.replace('\u2013', '-').replace('\u2014', '-')
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def _normalize_mention(self, s: str) -> str:
        """Normalize mention text"""
        s = self._clean_text(s)
        s = re.sub(r"('s)$", "", s, flags=re.IGNORECASE)
        return s
    
    def _extract_persons(self, text: str) -> List[Dict]:
        """Extract PERSON entities"""
        doc = self.nlp(text)
        mentions = []
        
        for ent in doc.ents:
            if ent.label_ != "PERSON":
                continue
            
            mentions.append({
                "text": self._normalize_mention(ent.text),
                "original_text": ent.text,
                "start": ent.start_char,
                "end": ent.end_char,
                "sentence": ent.sent.text if ent.sent else text
            })
        
        return mentions
    
    def _exact_match(self, mention: str) -> Optional[Dict]:
        """Try exact name/alias match"""
        return self.name_to_kol.get(mention.lower())
    
    def _semantic_search_kol(self, query: str, top_k: int = None) -> List[Dict]:
        """Semantic search in KOL DB"""
        if top_k is None:
            top_k = self.TOP_K_KOL
        
        query_emb = self.bi_encoder.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_emb)
        
        scores, indices = self.index.search(query_emb, top_k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.kols):
                kol_copy = self.kols[idx].copy()
                kol_copy["kol_score"] = float(score)
                results.append(kol_copy)
        
        return results
    
    def _wiki_search(self, query: str, top_k: int = None) -> List[Dict]:
        """Search Wikipedia"""
        if top_k is None:
            top_k = self.TOP_K_WIKI
        
        key = f"search:{query}:{top_k}"
        if key in self._wiki_search_cache:
            return self._wiki_search_cache[key]
        
        params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": top_k,
            "format": "json",
            "utf8": 1,
        }
        
        try:
            r = requests.get(
                self.WIKI_SEARCH_URL, 
                params=params, 
                headers=self.HEADERS, 
                timeout=10
            )
            r.raise_for_status()
            js = r.json()
            
            results = []
            for item in js.get("query", {}).get("search", []):
                results.append({
                    "title": item["title"],
                    "snippet": item.get("snippet", ""),
                    "wiki_score": item.get("score", 0) / 1000.0
                })
            
            self._wiki_search_cache[key] = results
            return results
        except:
            return []
    
    def _wiki_get_extract(self, title: str) -> str:
        """Get Wikipedia extract"""
        if title in self._wiki_extract_cache:
            return self._wiki_extract_cache[title]
        
        params = {
            "action": "query",
            "prop": "extracts",
            "exintro": True,
            "explaintext": True,
            "titles": title,
            "format": "json",
            "utf8": 1,
        }
        
        try:
            r = requests.get(
                self.WIKI_SEARCH_URL, 
                params=params, 
                headers=self.HEADERS, 
                timeout=10
            )
            r.raise_for_status()
            js = r.json()
            pages = js.get("query", {}).get("pages", {})
            
            extract = ""
            for pid, page in pages.items():
                extract = page.get("extract", "") or ""
                break
            
            self._wiki_extract_cache[title] = extract
            return extract
        except:
            return ""
    
    def _link_mention(self, mention: Dict) -> Dict:
        """Link a single mention"""
        mention_text = mention["text"]
        sentence = mention["sentence"]
        
        # STEP 1: Exact match
        exact_kol = self._exact_match(mention_text)
        if exact_kol:
            return {
                "mention": mention,
                "method": "exact_match",
                "linked_kol": exact_kol,
                "confidence": 1.0
            }
        
        # STEP 2: Direct semantic search
        kol_query = f"{mention_text}. Context: {sentence}"
        kol_candidates = self._semantic_search_kol(kol_query)
        
        best_kol = kol_candidates[0] if kol_candidates else None
        best_score = best_kol["kol_score"] if best_kol else 0.0
        
        if best_score >= self.KOL_DIRECT_THRESHOLD:
            return {
                "mention": mention,
                "method": "direct_kol_match",
                "linked_kol": best_kol,
                "confidence": best_score
            }
        
        # STEP 3: Wikipedia search
        wiki_query = f"{mention_text} {sentence[:50]}"
        wiki_candidates = self._wiki_search(wiki_query)
        
        if not wiki_candidates:
            return {
                "mention": mention,
                "method": "nil",
                "linked_kol": None,
                "confidence": 0.0
            }
        
        # STEP 4: Remap using Wikipedia
        best_remap_kol = None
        best_remap_score = 0.0
        
        for wiki_cand in wiki_candidates:
            wiki_title = wiki_cand["title"]
            
            # Try exact match with Wiki title
            kol_exact = self._exact_match(wiki_title)
            if kol_exact:
                best_remap_kol = kol_exact
                best_remap_score = 0.95
                break
            
            # Get extract and search
            extract = self._wiki_get_extract(wiki_title)
            remap_query = f"{wiki_title}. {extract[:300]}"
            remap_kols = self._semantic_search_kol(remap_query, top_k=3)
            
            for remap_kol in remap_kols:
                combined_score = (
                    wiki_cand["wiki_score"] * 0.3 + 
                    remap_kol["kol_score"] * 0.7
                )
                
                if combined_score > best_remap_score:
                    best_remap_score = combined_score
                    best_remap_kol = remap_kol
        
        if best_remap_score < self.KOL_WIKI_REMAP_THRESHOLD:
            best_remap_kol = None
        
        return {
            "mention": mention,
            "method": "wiki_remap" if best_remap_kol else "nil",
            "linked_kol": best_remap_kol,
            "confidence": best_remap_score
        }


# ========== EXAMPLE USAGE ==========
if __name__ == "__main__":
    pass