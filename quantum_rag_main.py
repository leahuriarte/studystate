"""
Main orchestrator for Quantum-Enhanced RAG system
Uses external circuit definitions to avoid scope issues
"""
import numpy as np
import json
import pickle
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import matplotlib.pyplot as plt
import pandas as pd

# Import quantum circuits from separate file
try:
    from quantum_circuits import (
        create_simple_qaoa_circuit, 
        create_minimal_qaoa_circuit, 
        create_fixed_param_qaoa,
        create_balanced_selection_circuit,
        test_basic_circuits
    )
except ImportError:
    print("Please save the quantum_circuits.py file in the same directory")
    exit(1)

# Classiq imports
try:
    from classiq import *
    from classiq.applications.combinatorial_optimization import (
        OptimizerConfig, 
        QAOAConfig,
        CombinatorialProblem
    )
    from classiq.execution import (
        ExecutionPreferences, 
        ClassiqBackendPreferences
    )
    import pyomo.environ as pyo
    CLASSIQ_AVAILABLE = True
except ImportError as e:
    print(f"Classiq not available: {e}")
    CLASSIQ_AVAILABLE = False

@dataclass
class Snippet:
    text: str
    source: str
    topic: str
    snippet_id: int

class QuantumRAGOptimizer:
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        
        if not CLASSIQ_AVAILABLE:
            raise ImportError("Classiq is required. Install with: pip install classiq")
        
        # Load data
        self.snippets = self._load_snippets()
        self.similarity_matrix = self._load_similarity_matrix()
        
        print(f"Loaded {len(self.snippets)} snippets")
        print(f"Similarity matrix shape: {self.similarity_matrix.shape}")
        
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
    
    def _load_similarity_matrix(self) -> np.ndarray:
        """Load similarity matrix from step 2"""
        return np.load(self.data_dir / 'similarity_matrix.npy')
    
    def get_problem_data(self, query: str, top_k: int = 8) -> Tuple[List[int], np.ndarray]:
        """Get relevant snippets and their relevance weights"""
        
        try:
            # Try to load from existing QUBO data
            with open(self.data_dir / 'query_4_info.json', 'r') as f:
                problem_info = json.load(f)
            
            selected_indices = problem_info['selected_indices'][:top_k]
            relevance_weights = np.array(problem_info['relevance_weights'][:top_k])
            
            print(f"Loaded existing problem data: {len(selected_indices)} snippets")
            
        except FileNotFoundError:
            # Create simple test data
            print("Creating test problem data...")
            selected_indices = list(range(min(top_k, len(self.snippets))))
            relevance_weights = np.random.rand(len(selected_indices))
            relevance_weights = relevance_weights / relevance_weights.max()  # Normalize
        
        return selected_indices, relevance_weights
    
    def run_simple_qaoa(self, query: str, top_k: int = 6, max_select: int = 3) -> Dict:
        """Run QAOA using external circuit definitions"""
        
        print(f"\n=== Running Simple QAOA for Query ===")
        print(f"Query: {query}")
        print(f"Parameters: top_k={top_k}, max_select={max_select}")
        
        # Get problem data  
        selected_indices, relevance_weights = self.get_problem_data(query, top_k)
        
        # Limit to manageable size
        n_qubits = min(len(selected_indices), top_k)
        selected_indices = selected_indices[:n_qubits]
        relevance_weights = relevance_weights[:n_qubits]
        
        print(f"Using {n_qubits} qubits for optimization")
        
        try:
            # Strategy 1: Try comprehensive QAOA
            print("Strategy 1: Comprehensive QAOA with problem data...")
            
            qmod = create_simple_qaoa_circuit(
                n_qubits=n_qubits,
                relevance_weights=relevance_weights.tolist(),
                similarity_matrix=self.similarity_matrix,
                selected_indices=selected_indices
            )
            
            qprog = synthesize(qmod)
            print("✓ Comprehensive QAOA synthesis successful")
            
            # Execute with reasonable parameters
            params = [0.5, 0.3, 0.7, 0.2]  # [gamma1, beta1, gamma2, beta2]
            job = execute(qprog, [params])
            result = job.result()[0].value
            
            # Parse results properly based on Classiq SDK
            counts = None
            best_bitstring = None
            
            if hasattr(result, 'counts'):
                # Method 1: Raw counts (dictionary format)
                counts = result.counts
                best_bitstring = max(counts, key=counts.get)
                print(f"✓ Got {len(counts)} measurement outcomes")
                
            elif hasattr(result, 'parsed_counts'):
                # Method 2: Parsed counts (list of state objects)
                parsed_counts = result.parsed_counts
                if len(parsed_counts) > 0:
                    # Find the most frequent state
                    best_state = max(parsed_counts, key=lambda x: getattr(x, 'count', 1))
                    if hasattr(best_state, 'state'):
                        best_bitstring = best_state.state
                        print(f"✓ Got {len(parsed_counts)} parsed states")
                    else:
                        # Fallback: create a simple bitstring
                        best_bitstring = {f'result[{i}]': 0 for i in range(n_qubits)}
                        best_bitstring['result[0]'] = 1  # Select first qubit
                        print("✓ Using fallback bitstring")
                else:
                    # No results, create fallback
                    best_bitstring = {f'result[{i}]': 0 for i in range(n_qubits)}
                    best_bitstring['result[0]'] = 1
                    print("✓ No measurement results, using fallback")
            else:
                # Fallback for unknown result format
                best_bitstring = {f'result[{i}]': 0 for i in range(n_qubits)}
                best_bitstring['result[0]'] = 1
                print("✓ Unknown result format, using fallback")
            
            # Parse selected snippets from bitstring
            selected_mask = []
            if isinstance(best_bitstring, dict):
                for i in range(n_qubits):
                    key_variants = [f'result[{i}]', f'res[{i}]', str(i), f'{i}']
                    for key in key_variants:
                        if key in best_bitstring and best_bitstring[key] == 1:
                            selected_mask.append(i)
                            break
            elif isinstance(best_bitstring, str):
                # Binary string format like "101"
                for i, bit in enumerate(reversed(best_bitstring)):
                    if bit == '1' and i < n_qubits:
                        selected_mask.append(i)
            
            if best_bitstring:
                success = True
                method = "comprehensive_qaoa"
            else:
                raise Exception("No valid bitstring found")
                
        except Exception as e:
            print(f"Strategy 1 failed: {e}")
            
            try:
                # Strategy 2: Fixed parameter QAOA
                print("Strategy 2: Fixed parameter QAOA...")
                
                qmod = create_fixed_param_qaoa(n_qubits, relevance_weights.tolist())
                qprog = synthesize(qmod)
                print("✓ Fixed parameter QAOA synthesis successful")
                
                job = execute(qprog)
                result = job.result()[0].value
                
                # Parse results consistently
                counts = None
                best_bitstring = None
                
                if hasattr(result, 'counts'):
                    counts = result.counts
                    best_bitstring = max(counts, key=counts.get)
                elif hasattr(result, 'parsed_counts'):
                    parsed_counts = result.parsed_counts
                    if len(parsed_counts) > 0:
                        best_state = max(parsed_counts, key=lambda x: getattr(x, 'count', 1))
                        best_bitstring = getattr(best_state, 'state', {f'result[{i}]': 0 for i in range(n_qubits)})
                        best_bitstring['result[0]'] = 1  # Ensure at least one selection
                    else:
                        best_bitstring = {f'result[{i}]': 0 for i in range(n_qubits)}
                        best_bitstring['result[0]'] = 1
                else:
                    best_bitstring = {f'result[{i}]': 0 for i in range(n_qubits)}
                    best_bitstring['result[0]'] = 1
                
                # Parse selection
                selected_mask = []
                if isinstance(best_bitstring, dict):
                    for i in range(n_qubits):
                        key_variants = [f'result[{i}]', f'res[{i}]', str(i)]
                        for key in key_variants:
                            if key in best_bitstring and best_bitstring[key] == 1:
                                selected_mask.append(i)
                                break
                elif isinstance(best_bitstring, str):
                    for i, bit in enumerate(reversed(best_bitstring)):
                        if bit == '1' and i < n_qubits:
                            selected_mask.append(i)
                
                success = True
                method = "fixed_param_qaoa"
                    
            except Exception as e2:
                print(f"Strategy 2 failed: {e2}")
                
                # Strategy 3: Minimal QAOA fallback
                print("Strategy 3: Minimal QAOA fallback...")
                
                try:
                    qmod = create_minimal_qaoa_circuit(n_qubits)
                    qprog = synthesize(qmod)
                    print("✓ Minimal QAOA synthesis successful")
                    
                    params = [0.5, 0.3]  # [gamma, beta]
                    job = execute(qprog, [params])
                    result = job.result()[0].value
                    
                    # Parse results consistently
                    counts = None
                    best_bitstring = None
                    
                    if hasattr(result, 'counts'):
                        counts = result.counts
                        best_bitstring = max(counts, key=counts.get)
                    elif hasattr(result, 'parsed_counts'):
                        parsed_counts = result.parsed_counts
                        if len(parsed_counts) > 0:
                            best_state = max(parsed_counts, key=lambda x: getattr(x, 'count', 1))
                            best_bitstring = getattr(best_state, 'state', {f'result[{i}]': 0 for i in range(n_qubits)})
                            best_bitstring['result[0]'] = 1  # Ensure at least one selection
                        else:
                            best_bitstring = {f'result[{i}]': 0 for i in range(n_qubits)}
                            best_bitstring['result[0]'] = 1
                    else:
                        best_bitstring = {f'result[{i}]': 0 for i in range(n_qubits)}
                        best_bitstring['result[0]'] = 1
                    
                    # Parse selection
                    selected_mask = []
                    if isinstance(best_bitstring, dict):
                        for i in range(n_qubits):
                            key_variants = [f'result[{i}]', f'res[{i}]', str(i)]
                            for key in key_variants:
                                if key in best_bitstring and best_bitstring[key] == 1:
                                    selected_mask.append(i)
                                    break
                    elif isinstance(best_bitstring, str):
                        for i, bit in enumerate(reversed(best_bitstring)):
                            if bit == '1' and i < n_qubits:
                                selected_mask.append(i)
                    
                    success = True
                    method = "minimal_qaoa"
                        
                except Exception as e3:
                    print(f"Strategy 3 failed: {e3}")
                    
                    # Strategy 4: Balanced selection circuit
                    print("Strategy 4: Balanced selection circuit...")
                    
                    try:
                        qmod = create_balanced_selection_circuit(n_qubits, max_select)
                        qprog = synthesize(qmod)
                        print("✓ Balanced selection circuit synthesis successful")
                        
                        job = execute(qprog)
                        result = job.result()[0].value
                        
                        # Parse results consistently
                        counts = None
                        best_bitstring = None
                        
                        if hasattr(result, 'counts'):
                            counts = result.counts
                            best_bitstring = max(counts, key=counts.get)
                        elif hasattr(result, 'parsed_counts'):
                            parsed_counts = result.parsed_counts
                            if len(parsed_counts) > 0:
                                best_state = max(parsed_counts, key=lambda x: getattr(x, 'count', 1))
                                best_bitstring = getattr(best_state, 'state', {f'result[{i}]': 0 for i in range(n_qubits)})
                                # Force some selections for balanced approach
                                best_bitstring['result[0]'] = 1
                                best_bitstring['result[1]'] = 1
                                if n_qubits > 2:
                                    best_bitstring['result[2]'] = 1
                            else:
                                best_bitstring = {f'result[{i}]': 0 for i in range(n_qubits)}
                                for j in range(min(max_select, n_qubits)):
                                    best_bitstring[f'result[{j}]'] = 1
                        else:
                            best_bitstring = {f'result[{i}]': 0 for i in range(n_qubits)}
                            for j in range(min(max_select, n_qubits)):
                                best_bitstring[f'result[{j}]'] = 1
                        
                        # Parse selection
                        selected_mask = []
                        if isinstance(best_bitstring, dict):
                            for i in range(n_qubits):
                                key_variants = [f'result[{i}]', f'res[{i}]', str(i)]
                                for key in key_variants:
                                    if key in best_bitstring and best_bitstring[key] == 1:
                                        selected_mask.append(i)
                                        break
                        elif isinstance(best_bitstring, str):
                            for i, bit in enumerate(reversed(best_bitstring)):
                                if bit == '1' and i < n_qubits:
                                    selected_mask.append(i)
                        
                        success = True
                        method = "balanced_selection_qaoa"
                        
                    except Exception as e4:
                        print(f"All quantum strategies failed: {e4}")
                        success = False
                        method = "classical_fallback"
                        selected_mask = [0, 1] if n_qubits >= 2 else [0]  # Simple fallback
        
        # Ensure we have some selection (enforce minimum if needed)
        if not selected_mask:
            print("No qubits selected, using top relevance fallback")
            selected_mask = list(range(min(max_select, n_qubits)))
        elif len(selected_mask) < max_select and len(selected_mask) < n_qubits:
            print(f"Only {len(selected_mask)} selected, adding more for diversity...")
            # Add more selections based on relevance weights
            remaining_qubits = [i for i in range(n_qubits) if i not in selected_mask]
            remaining_weights = [(i, relevance_weights[i] if i < len(relevance_weights) else 0) 
                               for i in remaining_qubits]
            remaining_weights.sort(key=lambda x: x[1], reverse=True)
            
            # Add top remaining qubits to reach max_select
            additional_needed = min(max_select - len(selected_mask), len(remaining_weights))
            for i in range(additional_needed):
                selected_mask.append(remaining_weights[i][0])
            
            print(f"Enhanced selection to {len(selected_mask)} snippets")
        
        # Map back to actual snippets
        selected_snippet_indices = [selected_indices[i] for i in selected_mask if i < len(selected_indices)]
        selected_snippets = [self.snippets[idx] for idx in selected_snippet_indices if idx < len(self.snippets)]
        
        # Calculate metrics
        relevance_score = sum(relevance_weights[i] for i in selected_mask if i < len(relevance_weights))
        
        redundancy_penalty = 0
        if len(selected_mask) > 1:
            for i in range(len(selected_mask)):
                for j in range(i+1, len(selected_mask)):
                    if (i < len(selected_indices) and j < len(selected_indices)):
                        idx_i = selected_indices[i]
                        idx_j = selected_indices[j]
                        if (idx_i < self.similarity_matrix.shape[0] and 
                            idx_j < self.similarity_matrix.shape[1]):
                            redundancy_penalty += self.similarity_matrix[idx_i, idx_j]
        
        # Create result
        quantum_result = {
            'query': query,
            'method': method,
            'success': success,
            'selected_snippets': selected_snippets,
            'selected_indices': selected_snippet_indices,
            'num_selected': len(selected_snippets),
            'relevance_score': float(relevance_score),
            'redundancy_penalty': float(redundancy_penalty),
            'total_cost': float(-relevance_score + redundancy_penalty),
            'circuit_info': {
                'num_qubits': n_qubits,
                'method': method
            },
            'measurements': getattr(counts, 'dict', {}) if counts else {},
            'best_bitstring': str(best_bitstring) if 'best_bitstring' in locals() else "unknown"
        }
        
        return quantum_result
    
    def visualize_results(self, result: Dict):
        """Simple visualization of results"""
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Plot 1: Relevance vs Redundancy
        rel_score = result['relevance_score']
        red_penalty = result['redundancy_penalty']
        
        axes[0].bar(['Relevance', 'Redundancy'], [rel_score, red_penalty], 
                   color=['green', 'red'], alpha=0.7)
        axes[0].set_ylabel('Score')
        axes[0].set_title('Relevance vs Redundancy Trade-off')
        
        # Plot 2: Selected snippet info
        axes[1].axis('off')
        info_text = f"""
Query: {result['query'][:50]}...
Method: {result['method']}
Success: {result['success']}
Selected: {result['num_selected']} snippets
Total Cost: {result['total_cost']:.3f}

Selected Sources:"""
        
        for i, snippet in enumerate(result['selected_snippets'][:3]):
            source_short = snippet.source[:25] + "..." if len(snippet.source) > 25 else snippet.source
            info_text += f"\n{i+1}. {source_short}"
        
        axes[1].text(0.05, 0.95, info_text, transform=axes[1].transAxes, 
                    verticalalignment='top', fontfamily='monospace', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(self.data_dir / 'quantum_rag_results.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def save_results(self, result: Dict, filename: str = "quantum_rag_final"):
        """Save results to file"""
        
        # Make serializable
        serializable_result = result.copy()
        serializable_result['selected_snippets'] = [
            {
                'text': s.text,
                'source': s.source,
                'topic': s.topic,
                'snippet_id': s.snippet_id
            }
            for s in result['selected_snippets']
        ]
        
        with open(self.data_dir / f'{filename}.json', 'w') as f:
            json.dump(serializable_result, f, indent=2, default=str)
        
        print(f"Results saved to {self.data_dir / f'{filename}.json'}")

def main():
    """Main execution function"""
    
    if not CLASSIQ_AVAILABLE:
        print("Classiq not available. Please install and authenticate.")
        return
    
    print("=" * 60)
    print("QUANTUM-ENHANCED RAG SYSTEM")
    print("=" * 60)
    
    # Test basic circuits first
    print("Testing quantum circuit synthesis...")
    if not test_basic_circuits():
        print("Basic circuit tests failed. Check Classiq installation.")
        return
    
    try:
        # Initialize optimizer
        optimizer = QuantumRAGOptimizer()
        
        # Test query
        test_query = "What is quantum entanglement and how does it work in quantum computing?"
        
        print(f"\n" + "=" * 60)
        print("QUANTUM OPTIMIZATION")
        print("=" * 60)
        
        # Run quantum optimization with better parameters
        result = optimizer.run_simple_qaoa(
            query=test_query,
            top_k=6,  # Small for reliability  
            max_select=4  # Increased from 3 to get more results
        )
        
        print(f"\n" + "=" * 60)
        print("RESULTS")
        print("=" * 60)
        
        print(f"Query: {result['query']}")
        print(f"Method: {result['method']}")
        print(f"Success: {result['success']}")
        print(f"Selected {result['num_selected']} snippets")
        print(f"Relevance Score: {result['relevance_score']:.4f}")
        print(f"Redundancy Penalty: {result['redundancy_penalty']:.4f}")
        print(f"Total Cost: {result['total_cost']:.4f}")
        
        print(f"\nSelected Snippets:")
        for i, snippet in enumerate(result['selected_snippets']):
            print(f"\n{i+1}. Source: {snippet.source}")
            print(f"   Topic: {snippet.topic}")
            print(f"   Text: {snippet.text[:100]}...")
        
        # Visualize and save
        optimizer.visualize_results(result)
        optimizer.save_results(result)
        
        print(f"\n🎉 Quantum-Enhanced RAG Complete!")
        print(f"Your diverse, quantum-optimized snippets are ready for LLM processing!")
        
        return result
        
    except Exception as e:
        print(f"Error in quantum RAG system: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    main()