"""
Drift Signature Store
Historical pattern database for recurring drift detection and model reuse.
"""

import pickle
import json
from pathlib import Path
from typing import List, Optional, Dict, Any
from collections import defaultdict
import numpy as np
import logging

from .drift_characterizer import DriftSignature

logger = logging.getLogger(__name__)


class DriftSignatureStore:
    """
    Persistent storage for drift signatures and associated models.
    Enables recurring drift detection and historical model reuse.
    """
    
    def __init__(self, storage_path: str = './data/drift_signatures'):
        """
        Initialize drift signature store.
        
        Args:
            storage_path: Directory to store signatures and models
        """
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)
        
        # In-memory cache
        self.signatures: List[DriftSignature] = []
        self.signature_index: Dict[str, List[int]] = defaultdict(list)  # hash -> indices
        self.stored_models: Dict[str, Any] = {}  # hash -> model state
        
        # Load existing signatures
        self._load_from_disk()
        
        logger.info(f"Initialized DriftSignatureStore with {len(self.signatures)} signatures")
    
    def add_signature(self, signature: DriftSignature, model_state: Optional[Any] = None):
        """
        Add new drift signature to store.
        
        Args:
            signature: Drift signature to store
            model_state: Optional model state to associate with this drift
        """
        self.signatures.append(signature)
        
        # Index by hash for fast lookup
        if signature.statistical_hash:
            idx = len(self.signatures) - 1
            self.signature_index[signature.statistical_hash].append(idx)
        
        # Store model if provided
        if model_state and signature.statistical_hash:
            self.stored_models[signature.statistical_hash] = model_state
        
        # Periodically save to disk
        if len(self.signatures) % 10 == 0:
            self._save_to_disk()
    
    def find_similar_signatures(self,
                                 query_signature: DriftSignature,
                                 top_k: int = 5,
                                 similarity_threshold: float = 0.8) -> List[DriftSignature]:
        """
        Find historically similar drift patterns.
        
        Args:
            query_signature: Signature to match
            top_k: Number of matches to return
            similarity_threshold: Minimum similarity score
            
        Returns:
            List of similar signatures
        """
        if not query_signature.statistical_hash:
            return []
        
        # Exact hash matches
        exact_matches = []
        if query_signature.statistical_hash in self.signature_index:
            indices = self.signature_index[query_signature.statistical_hash]
            exact_matches = [self.signatures[idx] for idx in indices]
        
        if exact_matches:
            logger.info(f"Found {len(exact_matches)} exact pattern matches")
            return exact_matches[:top_k]
        
        # Fuzzy matching based on characteristics
        similarities = []
        for sig in self.signatures:
            if sig.drift_type == query_signature.drift_type:
                similarity = self._compute_signature_similarity(query_signature, sig)
                if similarity >= similarity_threshold:
                    similarities.append((similarity, sig))
        
        # Sort by similarity and return top-k
        similarities.sort(key=lambda x: x[0], reverse=True)
        matches = [sig for _, sig in similarities[:top_k]]
        
        if matches:
            logger.info(f"Found {len(matches)} fuzzy pattern matches")
        
        return matches
    
    def get_model_for_signature(self, signature: DriftSignature) -> Optional[Any]:
        """
        Retrieve stored model for matching signature.
        
        Args:
            signature: Drift signature
            
        Returns:
            Model state if found, None otherwise
        """
        if not signature.statistical_hash:
            return None
        
        return self.stored_models.get(signature.statistical_hash)
    
    def _compute_signature_similarity(self,
                                       sig1: DriftSignature,
                                       sig2: DriftSignature) -> float:
        """
        Compute similarity between two signatures.
        
        Args:
            sig1: First signature
            sig2: Second signature
            
        Returns:
            Similarity score [0, 1]
        """
        # Weight different attributes
        weights = {
            'magnitude': 0.4,
            'duration': 0.2,
            'confidence': 0.2,
            'features': 0.2
        }
        
        similarities = {}
        
        # Magnitude similarity
        mag_diff = abs(sig1.magnitude - sig2.magnitude)
        similarities['magnitude'] = 1.0 / (1.0 + mag_diff)
        
        # Duration similarity
        dur_diff = abs(sig1.duration - sig2.duration)
        similarities['duration'] = 1.0 / (1.0 + dur_diff / 100.0)
        
        # Confidence similarity
        conf_diff = abs(sig1.confidence - sig2.confidence)
        similarities['confidence'] = 1.0 - conf_diff
        
        # Affected features similarity (Jaccard)
        if sig1.affected_features and sig2.affected_features:
            set1 = set(sig1.affected_features)
            set2 = set(sig2.affected_features)
            intersection = len(set1 & set2)
            union = len(set1 | set2)
            similarities['features'] = intersection / union if union > 0 else 0.0
        else:
            similarities['features'] = 0.0
        
        # Weighted sum
        total_similarity = sum(sim * weights[key] for key, sim in similarities.items())
        
        return total_similarity
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about stored signatures."""
        if not self.signatures:
            return {'total_signatures': 0}
        
        drift_types = defaultdict(int)
        for sig in self.signatures:
            drift_types[sig.drift_type] += 1
        
        magnitudes = [sig.magnitude for sig in self.signatures]
        durations = [sig.duration for sig in self.signatures]
        
        return {
            'total_signatures': len(self.signatures),
            'unique_patterns': len(self.signature_index),
            'stored_models': len(self.stored_models),
            'drift_type_distribution': dict(drift_types),
            'magnitude_stats': {
                'mean': float(np.mean(magnitudes)),
                'std': float(np.std(magnitudes)),
                'min': float(np.min(magnitudes)),
                'max': float(np.max(magnitudes))
            },
            'duration_stats': {
                'mean': float(np.mean(durations)),
                'std': float(np.std(durations)),
                'min': int(np.min(durations)),
                'max': int(np.max(durations))
            }
        }
    
    def export_signatures(self, filepath: str):
        """
        Export signatures to JSON file.
        
        Args:
            filepath: Output file path
        """
        data = [sig.to_dict() for sig in self.signatures]
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Exported {len(data)} signatures to {filepath}")
    
    def import_signatures(self, filepath: str):
        """
        Import signatures from JSON file.
        
        Args:
            filepath: Input file path
        """
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        for sig_dict in data:
            sig = DriftSignature.from_dict(sig_dict)
            self.add_signature(sig)
        
        logger.info(f"Imported {len(data)} signatures from {filepath}")
    
    def _save_to_disk(self):
        """Persist signatures and models to disk."""
        try:
            # Save signatures as JSON
            sig_file = self.storage_path / 'signatures.json'
            self.export_signatures(str(sig_file))
            
            # Save models as pickle
            models_file = self.storage_path / 'models.pkl'
            with open(models_file, 'wb') as f:
                pickle.dump(self.stored_models, f)
            
            logger.debug(f"Saved {len(self.signatures)} signatures to disk")
            
        except Exception as e:
            logger.error(f"Error saving to disk: {e}")
    
    def _load_from_disk(self):
        """Load signatures and models from disk."""
        try:
            # Load signatures
            sig_file = self.storage_path / 'signatures.json'
            if sig_file.exists():
                with open(sig_file, 'r') as f:
                    data = json.load(f)
                
                for sig_dict in data:
                    sig = DriftSignature.from_dict(sig_dict)
                    self.signatures.append(sig)
                    
                    if sig.statistical_hash:
                        idx = len(self.signatures) - 1
                        self.signature_index[sig.statistical_hash].append(idx)
            
            # Load models
            models_file = self.storage_path / 'models.pkl'
            if models_file.exists():
                with open(models_file, 'wb') as f:
                    self.stored_models = pickle.load(f)
            
            if self.signatures:
                logger.info(f"Loaded {len(self.signatures)} signatures from disk")
                
        except Exception as e:
            logger.warning(f"Error loading from disk: {e}")
    
    def clear(self):
        """Clear all signatures and models."""
        self.signatures = []
        self.signature_index = defaultdict(list)
        self.stored_models = {}
        logger.info("Signature store cleared")


class AdaptiveSignatureStore(DriftSignatureStore):
    """
    Enhanced signature store with adaptive pruning and consolidation.
    """
    
    def __init__(self, 
                 storage_path: str = './data/drift_signatures',
                 max_signatures: int = 1000,
                 consolidation_threshold: float = 0.95):
        """
        Initialize adaptive store.
        
        Args:
            storage_path: Storage directory
            max_signatures: Maximum signatures to keep
            consolidation_threshold: Merge signatures above this similarity
        """
        super().__init__(storage_path)
        self.max_signatures = max_signatures
        self.consolidation_threshold = consolidation_threshold
    
    def add_signature(self, signature: DriftSignature, model_state: Optional[Any] = None):
        """Override to add pruning and consolidation logic."""
        # Check for consolidation opportunity
        similar = self.find_similar_signatures(signature, top_k=1, 
                                               similarity_threshold=self.consolidation_threshold)
        
        if similar:
            # Update existing signature instead of adding new
            logger.info("Consolidating with similar existing signature")
            # Could update confidence or other attributes here
        else:
            super().add_signature(signature, model_state)
        
        # Prune if exceeding max
        if len(self.signatures) > self.max_signatures:
            self._prune_old_signatures()
    
    def _prune_old_signatures(self):
        """Remove oldest or least useful signatures."""
        # Keep most recent max_signatures
        cutoff = len(self.signatures) - self.max_signatures
        
        if cutoff > 0:
            self.signatures = self.signatures[cutoff:]
            
            # Rebuild index
            self.signature_index = defaultdict(list)
            for idx, sig in enumerate(self.signatures):
                if sig.statistical_hash:
                    self.signature_index[sig.statistical_hash].append(idx)
            
            logger.info(f"Pruned {cutoff} old signatures")