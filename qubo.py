import numpy as np
import json
import pickle
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import matplotlib.pyplot as plt
from rank_bm25 import BM25Okapi
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import string

@dataclass
class Snippet:
    text: str
    source: str
    topic: str
    snippet_id: int

class QUBOFormulator:
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        
        # Load data from previous steps
        self.snippets = self._load_snippets()
        self.embeddings = self._load_embeddings()
        self.similarity_matrix = self._load_similarity_matrix()
        self.bm25 = self._load_bm25()
        
        # QUBO parameters
        self.alpha = 1.0  # Redundancy penalty weight
        self.max_snippets = 10  # Constraint on number of selected snippets
        
        # Preprocessing for BM25
        try:
            stopwords.words('english')
        except:
            nltk.download('stopwords')
            nltk.download('punkt')
        self.stop_words = set(stopwords.words('english'))
        
    def _load_snippets(self) -> List[Snippet]:
        """Load snippets from step 1"""
        with open(self.data_dir / 'snippets.json', 'r') as f:
            snippets_data = json.load(f)
        
        return [
            Snippet(
                text=s['text'],
                source=s['source'], 
                topic=s['topic'],
                snippet_id=s['snippet_id']
            )
            for s in snippets_data
        ]
    
    def _load_embeddings(self) -> np.ndarray:
        """Load embeddings from step 2"""
        return np.load(self.data_dir / 'embeddings.npy')
    
    def _load_similarity_matrix(self) -> np.ndarray:
        """Load similarity matrix from step 2"""
        return np.load(self.data_dir / 'similarity_matrix.npy')
    
    def _load_bm25(self) -> BM25Okapi:
        """Load BM25 index from step 1"""
        with open(self.data_dir / 'bm25_index.pkl', 'rb') as f:
            return pickle.load(f)
    
    def preprocess_query(self, query: str) -> List[str]:
        """Preprocess query for BM25 (same as step 1)"""
        query = query.lower()
        query = query.translate(str.maketrans('', '', string.punctuation))
        tokens = word_tokenize(query)
        tokens = [token for token in tokens if token not in self.stop_words and len(token) > 2]
        return tokens
    
    def get_relevance_weights(self, query: str, top_k: int = 60) -> Tuple[np.ndarray, List[int]]:
        """Get BM25 relevance weights for query"""
        # Get BM25 scores
        query_tokens = self.preprocess_query(query)
        scores = self.bm25.get_scores(query_tokens)
        
        # Get top-k indices
        top_indices = scores.argsort()[-top_k:][::-1]
        top_scores = scores[top_indices]
        
        # Normalize scores to [0, 1] range
        if top_scores.max() > 0:
            normalized_scores = top_scores / top_scores.max()
        else:
            normalized_scores = np.ones_like(top_scores)
        
        return normalized_scores, top_indices.tolist()
    
    def build_qubo_matrix(self, query: str, top_k: int = 60) -> Tuple[np.ndarray, Dict]:
        """Build QUBO matrix for the optimization problem"""
        # Get relevance weights and indices for top-k snippets
        relevance_weights, selected_indices = self.get_relevance_weights(query, top_k)
        
        # Extract similarity submatrix for selected snippets
        similarity_submatrix = self.similarity_matrix[np.ix_(selected_indices, selected_indices)]
        
        # Build QUBO matrix Q where objective = x^T Q x
        # Our objective: minimize -∑w_i x_i + α∑s_ij x_i x_j
        # In matrix form: minimize x^T Q x where Q_ii = -w_i, Q_ij = α*s_ij/2 (for i≠j)
        
        n = len(selected_indices)
        Q = np.zeros((n, n))
        
        # Diagonal terms: -w_i (negative because we want to maximize relevance)
        np.fill_diagonal(Q, -relevance_weights)
        
        # Off-diagonal terms: α*s_ij/2 (divided by 2 because x_i*x_j appears twice in expansion)
        for i in range(n):
            for j in range(i+1, n):
                Q[i, j] = self.alpha * similarity_submatrix[i, j] / 2
                Q[j, i] = Q[i, j]  # Symmetric
        
        # Problem metadata
        problem_info = {
            'query': query,
            'num_variables': n,
            'selected_indices': selected_indices,
            'alpha': self.alpha,
            'max_snippets': self.max_snippets,
            'relevance_weights': relevance_weights.tolist(),
            'top_k': top_k
        }
        
        return Q, problem_info
    
    def evaluate_solution(self, bitstring: List[int], problem_info: Dict) -> Dict:
        """Evaluate a solution bitstring"""
        x = np.array(bitstring)
        selected_indices = problem_info['selected_indices']
        relevance_weights = np.array(problem_info['relevance_weights'])
        
        # Get indices of selected snippets
        selected_mask = x == 1
        selected_snippet_indices = [selected_indices[i] for i in range(len(selected_indices)) if selected_mask[i]]
        
        if len(selected_snippet_indices) == 0:
            return {
                'total_cost': float('inf'),
                'relevance_score': 0,
                'redundancy_penalty': 0,
                'num_selected': 0,
                'selected_snippets': []
            }
        
        # Calculate relevance score (higher is better, so we negate in cost)
        relevance_score = np.sum(relevance_weights[selected_mask])
        
        # Calculate redundancy penalty
        redundancy_penalty = 0
        if np.sum(selected_mask) > 1:
            selected_sim_indices = np.where(selected_mask)[0]
            for i in range(len(selected_sim_indices)):
                for j in range(i+1, len(selected_sim_indices)):
                    idx_i = selected_indices[selected_sim_indices[i]]
                    idx_j = selected_indices[selected_sim_indices[j]]
                    redundancy_penalty += self.similarity_matrix[idx_i, idx_j]
        
        redundancy_penalty *= self.alpha
        
        # Total cost (we want to minimize this)
        total_cost = -relevance_score + redundancy_penalty
        
        # Get selected snippets
        selected_snippets = [self.snippets[idx] for idx in selected_snippet_indices]
        
        return {
            'total_cost': total_cost,
            'relevance_score': relevance_score,
            'redundancy_penalty': redundancy_penalty,
            'num_selected': len(selected_snippet_indices),
            'selected_snippets': selected_snippets,
            'selected_indices': selected_snippet_indices
        }
    
    def classical_greedy_baseline(self, query: str, top_k: int = 60, max_select: int = 10) -> Dict:
        """Classical greedy algorithm for comparison"""
        relevance_weights, selected_indices = self.get_relevance_weights(query, top_k)
        
        selected = []
        remaining = list(range(len(selected_indices)))
        
        while len(selected) < max_select and remaining:
            best_gain = -float('inf')
            best_idx = None
            
            for candidate in remaining:
                # Calculate gain of adding this candidate
                relevance_gain = relevance_weights[candidate]
                
                # Calculate redundancy penalty with already selected
                redundancy_penalty = 0
                for already_selected in selected:
                    idx_candidate = selected_indices[candidate]
                    idx_selected = selected_indices[already_selected]
                    redundancy_penalty += self.similarity_matrix[idx_candidate, idx_selected]
                
                redundancy_penalty *= self.alpha
                net_gain = relevance_gain - redundancy_penalty
                
                if net_gain > best_gain:
                    best_gain = net_gain
                    best_idx = candidate
            
            if best_idx is not None:
                selected.append(best_idx)
                remaining.remove(best_idx)
            else:
                break
        
        # Create bitstring
        bitstring = [0] * len(selected_indices)
        for idx in selected:
            bitstring[idx] = 1
        
        # Build problem info for evaluation
        problem_info = {
            'query': query,
            'selected_indices': selected_indices,
            'alpha': self.alpha,
            'relevance_weights': relevance_weights.tolist()
        }
        
        return self.evaluate_solution(bitstring, problem_info)
    
    def analyze_qubo_properties(self, Q: np.ndarray, problem_info: Dict):
        """Analyze properties of the QUBO matrix"""
        print(f"QUBO Analysis for query: '{problem_info['query']}'")
        print(f"Matrix size: {Q.shape}")
        print(f"Alpha (redundancy weight): {problem_info['alpha']}")
        print(f"Number of variables: {problem_info['num_variables']}")
        
        # Eigenvalue analysis
        eigenvals = np.linalg.eigvals(Q)
        print(f"\nMatrix properties:")
        print(f"Trace: {np.trace(Q):.4f}")
        print(f"Determinant: {np.linalg.det(Q):.4e}")
        print(f"Condition number: {np.linalg.cond(Q):.2e}")
        print(f"Eigenvalue range: [{eigenvals.min():.4f}, {eigenvals.max():.4f}]")
        
        # Diagonal vs off-diagonal analysis
        diag_elements = np.diag(Q)
        off_diag_elements = Q[np.triu_indices_from(Q, k=1)]
        
        print(f"\nDiagonal (relevance) terms:")
        print(f"Range: [{diag_elements.min():.4f}, {diag_elements.max():.4f}]")
        print(f"Mean: {diag_elements.mean():.4f}")
        
        print(f"\nOff-diagonal (redundancy) terms:")
        print(f"Range: [{off_diag_elements.min():.4f}, {off_diag_elements.max():.4f}]")
        print(f"Mean: {off_diag_elements.mean():.4f}")
        
        # Visualize matrix
        plt.figure(figsize=(10, 4))
        
        plt.subplot(1, 2, 1)
        plt.imshow(Q, cmap='RdBu_r', aspect='auto')
        plt.colorbar(label='QUBO Coefficient')
        plt.title('QUBO Matrix')
        plt.xlabel('Variable j')
        plt.ylabel('Variable i')
        
        plt.subplot(1, 2, 2)
        plt.hist(diag_elements, alpha=0.7, label='Diagonal (relevance)', bins=20)
        plt.hist(off_diag_elements, alpha=0.7, label='Off-diagonal (redundancy)', bins=20)
        plt.xlabel('Coefficient Value')
        plt.ylabel('Frequency')
        plt.title('QUBO Coefficient Distribution')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(self.data_dir / 'qubo_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_qubo_problem(self, Q: np.ndarray, problem_info: Dict, filename: str = "qubo_problem"):
        """Save QUBO problem for quantum optimization"""
        # Save QUBO matrix
        np.save(self.data_dir / f'{filename}_matrix.npy', Q)
        
        # Save problem info
        with open(self.data_dir / f'{filename}_info.json', 'w') as f:
            json.dump(problem_info, f, indent=2)
        
        print(f"QUBO problem saved as {filename}")
        
        return str(self.data_dir / f'{filename}_matrix.npy'), str(self.data_dir / f'{filename}_info.json')

# Example usage
if __name__ == "__main__":
    # Initialize QUBO formulator
    qubo = QUBOFormulator()
    
    # Test queries
    test_queries = [
        "What is quantum entanglement?",
        "How does machine learning work?", 
        "Climate change effects on ocean",
        "Genetic engineering applications"
    ]
    
    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"Processing query: {query}")
        print('='*60)
        
        # Build QUBO matrix
        Q, problem_info = qubo.build_qubo_matrix(query, top_k=30)  # Smaller for testing
        
        # Analyze QUBO properties
        qubo.analyze_qubo_properties(Q, problem_info)
        
        # Run classical baseline
        print(f"\nClassical greedy baseline:")
        baseline_result = qubo.classical_greedy_baseline(query, top_k=30, max_select=5)
        print(f"Selected {baseline_result['num_selected']} snippets")
        print(f"Total cost: {baseline_result['total_cost']:.4f}")
        print(f"Relevance score: {baseline_result['relevance_score']:.4f}")
        print(f"Redundancy penalty: {baseline_result['redundancy_penalty']:.4f}")
        
        # Show selected snippets
        print(f"\nSelected snippets:")
        for i, snippet in enumerate(baseline_result['selected_snippets'][:3]):  # Show first 3
            print(f"{i+1}. {snippet.source}")
            print(f"   {snippet.text[:150]}...")
        
        # Save QUBO problem
        matrix_file, info_file = qubo.save_qubo_problem(Q, problem_info, f"query_{len(test_queries)}")
        
        if len(test_queries) == 1:  # Only process first query for demo
            break
    
    print(f"\nStep 3 complete! QUBO formulation ready for quantum optimization.")
    print(f"Next: Use Classiq to build QAOA circuit from the QUBO matrix.")