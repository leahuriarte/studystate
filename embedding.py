import numpy as np
import json
import pickle
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path
import torch
from typing import List, Dict, Tuple
from dataclasses import dataclass
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

@dataclass
class Snippet:
    text: str
    source: str
    topic: str
    snippet_id: int

class EmbeddingProcessor:
    def __init__(self, data_dir: str = "data", model_name: str = "all-MiniLM-L6-v2"):
        self.data_dir = Path(data_dir)
        self.model_name = model_name
        
        # Load the embedding model
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        
        # Check if GPU is available
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        print(f"Using device: {self.device}")
        
        self.snippets = []
        self.embeddings = None
        self.similarity_matrix = None
        
    def load_snippets(self) -> List[Snippet]:
        """Load snippets from step 1"""
        snippets_file = self.data_dir / 'snippets.json'
        if not snippets_file.exists():
            raise FileNotFoundError("snippets.json not found. Run step 1 first!")
            
        with open(snippets_file, 'r') as f:
            snippets_data = json.load(f)
        
        snippets = [
            Snippet(
                text=s['text'],
                source=s['source'],
                topic=s['topic'],
                snippet_id=s['snippet_id']
            )
            for s in snippets_data
        ]
        
        print(f"Loaded {len(snippets)} snippets")
        return snippets
    
    def generate_embeddings(self, snippets: List[Snippet], batch_size: int = 32) -> np.ndarray:
        """Generate embeddings for all snippets"""
        print("Generating embeddings...")
        
        # Extract texts
        texts = [snippet.text for snippet in snippets]
        
        # Generate embeddings in batches
        embeddings = []
        for i in tqdm(range(0, len(texts), batch_size), desc="Embedding batches"):
            batch_texts = texts[i:i + batch_size]
            batch_embeddings = self.model.encode(batch_texts, convert_to_numpy=True)
            embeddings.append(batch_embeddings)
        
        # Concatenate all embeddings
        embeddings = np.vstack(embeddings)
        
        print(f"Generated embeddings shape: {embeddings.shape}")
        return embeddings
    
    def compute_similarity_matrix(self, embeddings: np.ndarray) -> np.ndarray:
        """Compute pairwise cosine similarity matrix"""
        print("Computing similarity matrix...")
        
        # Compute cosine similarity
        similarity_matrix = cosine_similarity(embeddings)
        
        # Set diagonal to 0 (snippet shouldn't be similar to itself for diversity purposes)
        np.fill_diagonal(similarity_matrix, 0)
        
        print(f"Similarity matrix shape: {similarity_matrix.shape}")
        print(f"Mean similarity: {similarity_matrix.mean():.4f}")
        print(f"Max similarity: {similarity_matrix.max():.4f}")
        print(f"Min similarity: {similarity_matrix.min():.4f}")
        
        return similarity_matrix
    
    def analyze_similarity_distribution(self, similarity_matrix: np.ndarray):
        """Analyze and visualize similarity distribution"""
        # Get upper triangle (avoid double counting)
        upper_triangle = np.triu(similarity_matrix, k=1)
        similarities = upper_triangle[upper_triangle != 0]
        
        # Statistics
        print(f"\nSimilarity Distribution:")
        print(f"Mean: {similarities.mean():.4f}")
        print(f"Std: {similarities.std():.4f}")
        print(f"Median: {np.median(similarities):.4f}")
        print(f"95th percentile: {np.percentile(similarities, 95):.4f}")
        print(f"99th percentile: {np.percentile(similarities, 99):.4f}")
        
        # Plot distribution
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.hist(similarities, bins=50, alpha=0.7, edgecolor='black')
        plt.xlabel('Cosine Similarity')
        plt.ylabel('Frequency')
        plt.title('Distribution of Pairwise Similarities')
        plt.axvline(similarities.mean(), color='red', linestyle='--', label=f'Mean: {similarities.mean():.3f}')
        plt.legend()
        
        plt.subplot(1, 2, 2)
        plt.boxplot(similarities)
        plt.ylabel('Cosine Similarity')
        plt.title('Similarity Distribution (Box Plot)')
        
        plt.tight_layout()
        plt.savefig(self.data_dir / 'similarity_distribution.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return similarities
    
    def find_most_similar_pairs(self, snippets: List[Snippet], similarity_matrix: np.ndarray, top_k: int = 5):
        """Find and display most similar snippet pairs"""
        print(f"\nTop {top_k} most similar snippet pairs:")
        
        # Get indices of top similarities (excluding diagonal)
        np.fill_diagonal(similarity_matrix, -1)  # Temporarily set diagonal to -1
        flat_indices = np.argsort(similarity_matrix.flatten())[-top_k:][::-1]
        pairs = [(idx // len(snippets), idx % len(snippets)) for idx in flat_indices]
        
        for i, (idx1, idx2) in enumerate(pairs):
            similarity = similarity_matrix[idx1, idx2]
            snippet1 = snippets[idx1]
            snippet2 = snippets[idx2]
            
            print(f"\n{i+1}. Similarity: {similarity:.4f}")
            print(f"Snippet {idx1} ({snippet1.topic}): {snippet1.text[:100]}...")
            print(f"Snippet {idx2} ({snippet2.topic}): {snippet2.text[:100]}...")
            print("-" * 80)
    
    def save_embeddings_and_similarity(self, embeddings: np.ndarray, similarity_matrix: np.ndarray):
        """Save embeddings and similarity matrix"""
        # Save embeddings
        np.save(self.data_dir / 'embeddings.npy', embeddings)
        
        # Save similarity matrix
        np.save(self.data_dir / 'similarity_matrix.npy', similarity_matrix)
        
        # Save metadata
        metadata = {
            'model_name': self.model_name,
            'embedding_dim': embeddings.shape[1],
            'num_snippets': embeddings.shape[0],
            'device_used': self.device
        }
        
        with open(self.data_dir / 'embedding_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Saved embeddings and similarity matrix to {self.data_dir}")
    
    def load_embeddings_and_similarity(self) -> Tuple[np.ndarray, np.ndarray]:
        """Load saved embeddings and similarity matrix"""
        embeddings = np.load(self.data_dir / 'embeddings.npy')
        similarity_matrix = np.load(self.data_dir / 'similarity_matrix.npy')
        
        with open(self.data_dir / 'embedding_metadata.json', 'r') as f:
            metadata = json.load(f)
        
        print(f"Loaded embeddings: {embeddings.shape}")
        print(f"Loaded similarity matrix: {similarity_matrix.shape}")
        print(f"Model used: {metadata['model_name']}")
        
        return embeddings, similarity_matrix
    
    def create_topic_similarity_heatmap(self, snippets: List[Snippet], similarity_matrix: np.ndarray):
        """Create heatmap showing average similarity between topics"""
        # Get unique topics
        topics = list(set(snippet.topic for snippet in snippets))
        topic_to_indices = {topic: [] for topic in topics}
        
        # Group snippet indices by topic
        for i, snippet in enumerate(snippets):
            topic_to_indices[snippet.topic].append(i)
        
        # Compute average similarity between topics
        topic_similarity = np.zeros((len(topics), len(topics)))
        
        for i, topic1 in enumerate(topics):
            for j, topic2 in enumerate(topics):
                if i != j:
                    indices1 = topic_to_indices[topic1]
                    indices2 = topic_to_indices[topic2]
                    
                    # Get similarities between all pairs
                    sims = []
                    for idx1 in indices1:
                        for idx2 in indices2:
                            sims.append(similarity_matrix[idx1, idx2])
                    
                    topic_similarity[i, j] = np.mean(sims) if sims else 0
        
        # Create heatmap
        plt.figure(figsize=(10, 8))
        sns.heatmap(topic_similarity, 
                   xticklabels=topics, 
                   yticklabels=topics,
                   annot=True, 
                   fmt='.3f',
                   cmap='viridis')
        plt.title('Average Cosine Similarity Between Topics')
        plt.xlabel('Topic')
        plt.ylabel('Topic')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(self.data_dir / 'topic_similarity_heatmap.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return topic_similarity, topics

# Example usage and testing
if __name__ == "__main__":
    # Initialize processor
    processor = EmbeddingProcessor()
    
    # Load snippets from step 1
    snippets = processor.load_snippets()
    processor.snippets = snippets
    
    # Generate embeddings
    embeddings = processor.generate_embeddings(snippets)
    processor.embeddings = embeddings
    
    # Compute similarity matrix
    similarity_matrix = processor.compute_similarity_matrix(embeddings)
    processor.similarity_matrix = similarity_matrix
    
    # Analyze similarity distribution
    similarities = processor.analyze_similarity_distribution(similarity_matrix)
    
    # Find most similar pairs
    processor.find_most_similar_pairs(snippets, similarity_matrix, top_k=5)
    
    # Create topic similarity heatmap
    topic_sim, topics = processor.create_topic_similarity_heatmap(snippets, similarity_matrix)
    
    # Save everything
    processor.save_embeddings_and_similarity(embeddings, similarity_matrix)
    
    print("\nStep 2 complete! Ready for QUBO formulation.")
    print(f"Embeddings shape: {embeddings.shape}")
    print(f"Similarity matrix shape: {similarity_matrix.shape}")
    print(f"Data saved to: {processor.data_dir}")