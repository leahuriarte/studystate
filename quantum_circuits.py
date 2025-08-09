"""
Pure quantum circuit definitions for Quantum RAG
Separate from class methods to avoid scope issues with Classiq
"""
import numpy as np
from classiq import *

def create_simple_qaoa_circuit(n_qubits: int, relevance_weights: list, 
                              similarity_matrix: np.ndarray, selected_indices: list):
    """Create a simple QAOA circuit for snippet selection with better float handling"""
    
    # Convert and clean all floating point values
    clean_weights = []
    for i in range(n_qubits):
        if i < len(relevance_weights):
            # Round to avoid precision issues and ensure reasonable range
            weight = float(relevance_weights[i])
            weight = max(0.1, min(2.0, weight))  # Clamp to reasonable range
            clean_weights.append(round(weight, 3))  # Round to 3 decimal places
        else:
            clean_weights.append(0.1)
    
    @qfunc
    def qaoa_mixer(beta: CReal, qubits: QArray[QBit]):
        """Mixer Hamiltonian - X rotations on all qubits"""
        repeat(qubits.len, lambda i: RX(2 * beta, qubits[i]))
    
    @qfunc  
    def qaoa_cost_phase(gamma: CReal, qubits: QArray[QBit]):
        """Cost Hamiltonian - Z and ZZ rotations with clean float handling"""
        
        # Single qubit terms (relevance scores) - use cleaned weights
        for i in range(n_qubits):
            weight = clean_weights[i]
            # Negative rotation to favor |1> states (higher relevance)
            RZ(-2.0 * gamma * weight, qubits[i])
        
        # Two qubit terms (similarity penalties) - with safer float handling
        for i in range(n_qubits):
            for j in range(i+1, n_qubits):
                if (i < len(selected_indices) and j < len(selected_indices) and
                    selected_indices[i] < similarity_matrix.shape[0] and 
                    selected_indices[j] < similarity_matrix.shape[1]):
                    
                    sim = float(similarity_matrix[selected_indices[i], selected_indices[j]])
                    sim = max(0.0, min(1.0, sim))  # Clamp similarity to [0,1]
                    
                    if sim > 0.2:  # Only significant similarities
                        clean_sim = round(sim, 3)  # Round to avoid precision issues
                        # RZZ decomposition with cleaned values
                        CX(qubits[i], qubits[j])
                        RZ(2.0 * gamma * clean_sim, qubits[j])  # Positive penalty for similarity
                        CX(qubits[i], qubits[j])
    
    @qfunc
    def qaoa_ansatz(params: CArray[CReal, 4], qubits: QArray[QBit]):
        """2-layer QAOA ansatz with conservative parameters"""
        # Initialize in equal superposition
        hadamard_transform(qubits)
        
        # Layer 1 - use more conservative parameters
        qaoa_cost_phase(params[0] * 0.5, qubits)  # Scale down gamma
        qaoa_mixer(params[1] * 0.5, qubits)       # Scale down beta
        
        # Layer 2 - even more conservative
        qaoa_cost_phase(params[2] * 0.3, qubits)
        qaoa_mixer(params[3] * 0.3, qubits)
    
    @qfunc
    def main(params: CArray[CReal, 4], result: Output[QArray[QBit, n_qubits]]):
        allocate(n_qubits, result)
        qaoa_ansatz(params, result)
    
    return create_model(main)

def create_minimal_qaoa_circuit(n_qubits: int = 4):
    """Create minimal QAOA for testing - only single qubit gates"""
    
    @qfunc
    def simple_mixer(beta: CReal, qubits: QArray[QBit]):
        repeat(qubits.len, lambda i: RX(2 * beta, qubits[i]))
    
    @qfunc
    def simple_cost(gamma: CReal, qubits: QArray[QBit]):
        # Very simple: only single-qubit Z rotations
        for i in range(qubits.len):
            weight = 0.5 + 0.1 * i  # Simple weights
            RZ(gamma * weight, qubits[i])
    
    @qfunc
    def simple_qaoa(params: CArray[CReal, 2], qubits: QArray[QBit]):
        hadamard_transform(qubits)
        simple_cost(params[0], qubits)
        simple_mixer(params[1], qubits)
    
    @qfunc
    def main(params: CArray[CReal, 2], result: Output[QArray[QBit, n_qubits]]):
        allocate(n_qubits, result)
        simple_qaoa(params, result)
    
    return create_model(main)

def create_fixed_param_qaoa(n_qubits: int, weights: list):
    """QAOA with fixed parameters optimized for multiple selections"""
    
    # Convert weights to fixed values and normalize better
    weight_sum = sum(abs(w) for w in weights) if weights else 1.0
    normalized_weights = [w/weight_sum for w in weights] if weights else [1.0] * n_qubits
    
    @qfunc
    def fixed_cost(qubits: QArray[QBit]):
        # More aggressive gamma to encourage selections
        gamma = 1.2  # Increased from 0.5
        for i in range(qubits.len):
            weight = normalized_weights[i] if i < len(normalized_weights) else 0.1
            # Make weights more favorable (encourage |1> states)
            favorable_weight = weight + 0.3  # Bias toward selection
            RZ(-2 * gamma * favorable_weight, qubits[i])  # Negative to favor |1>
    
    @qfunc
    def fixed_mixer(qubits: QArray[QBit]):
        # Lighter mixing to preserve selections
        beta = 0.2  # Reduced from 0.3
        repeat(qubits.len, lambda i: RX(2 * beta, qubits[i]))
    
    @qfunc
    def main(result: Output[QArray[QBit, n_qubits]]):
        allocate(n_qubits, result)
        hadamard_transform(result)
        
        # Two QAOA layers for better optimization
        fixed_cost(result)
        fixed_mixer(result)
        
        # Second layer with different parameters
        gamma2 = 0.8
        beta2 = 0.15
        for i in range(result.len):
            weight = normalized_weights[i] if i < len(normalized_weights) else 0.1
            RZ(-2 * gamma2 * (weight + 0.2), result[i])
        repeat(result.len, lambda i: RX(2 * beta2, result[i]))
    
    return create_model(main)

def create_balanced_selection_circuit(n_qubits: int, target_selections: int = 3):
    """Create a circuit biased toward selecting exactly target_selections qubits"""
    
    @qfunc
    def balanced_cost(qubits: QArray[QBit]):
        # Encourage exactly target_selections by using a quadratic penalty
        # This is a simplified version - in practice you'd use more sophisticated encoding
        
        # Bias each qubit toward selection
        gamma = 0.8
        for i in range(qubits.len):
            # Negative RZ encourages |1> state
            RZ(-gamma, qubits[i])
        
        # Add pairwise interactions to balance selections
        beta_pair = 0.3
        for i in range(qubits.len):
            for j in range(i+1, qubits.len):
                # Light penalty for too many simultaneous selections
                CX(qubits[i], qubits[j])
                RZ(beta_pair, qubits[j])
                CX(qubits[i], qubits[j])
    
    @qfunc
    def balanced_mixer(qubits: QArray[QBit]):
        # Light mixing
        beta = 0.2
        repeat(qubits.len, lambda i: RX(2 * beta, qubits[i]))
    
    @qfunc
    def main(result: Output[QArray[QBit, n_qubits]]):
        allocate(n_qubits, result)
        hadamard_transform(result)
        
        # Three layers for better balance
        balanced_cost(result)
        balanced_mixer(result)
        
        balanced_cost(result)
        balanced_mixer(result)
        
        # Final light cost layer
        gamma_final = 0.4
        for i in range(result.len):
            RZ(-gamma_final, result[i])
    
    return create_model(main)

def create_multi_select_circuit(n_qubits: int = 4):
    """Ultra-simple circuit that encourages multiple selections"""
    
    @qfunc
    def main(result: Output[QArray[QBit, n_qubits]]):
        allocate(n_qubits, result)
        
        # Start with superposition
        hadamard_transform(result)
        
        # Bias toward selection with different weights
        weights = [0.8, 0.6, 0.4, 0.3]  # Decreasing preference
        for i in range(n_qubits):
            weight = weights[i] if i < len(weights) else 0.2
            # Negative RZ to favor |1> states
            RZ(-weight, result[i])
        
        # Light mixing
        repeat(n_qubits, lambda i: RX(0.3, result[i]))
        
        # Second round with lighter bias
        for i in range(n_qubits):
            weight = weights[i] if i < len(weights) else 0.2
            RZ(-weight * 0.5, result[i])
    
    return create_model(main)

def create_ultra_simple_circuit(n_qubits: int = 3):
    """Ultra-simple circuit with just H and RZ gates"""
    
    @qfunc
    def main(result: Output[QArray[QBit, n_qubits]]):
        allocate(n_qubits, result)
        
        # Simple superposition + phase
        hadamard_transform(result)
        
        # Simple phase rotations
        for i in range(n_qubits):
            phase = 0.1 * (i + 1)
            RZ(phase, result[i])
    
    return create_model(main)

def create_balanced_selection_circuit(n_qubits: int, target_selections: int = 3):
    """Create a circuit biased toward selecting exactly target_selections qubits"""
    
    @qfunc
    def balanced_cost(qubits: QArray[QBit]):
        # Encourage exactly target_selections by using a quadratic penalty
        # This is a simplified version - in practice you'd use more sophisticated encoding
        
        # Bias each qubit toward selection
        gamma = 0.8
        for i in range(qubits.len):
            # Negative RZ encourages |1> state
            RZ(-gamma, qubits[i])
        
        # Add pairwise interactions to balance selections
        beta_pair = 0.3
        for i in range(qubits.len):
            for j in range(i+1, qubits.len):
                # Light penalty for too many simultaneous selections
                CX(qubits[i], qubits[j])
                RZ(beta_pair, qubits[j])
                CX(qubits[i], qubits[j])
    
    @qfunc
    def balanced_mixer(qubits: QArray[QBit]):
        # Light mixing
        beta = 0.2
        repeat(qubits.len, lambda i: RX(2 * beta, qubits[i]))
    
    @qfunc
    def main(result: Output[QArray[QBit, n_qubits]]):
        allocate(n_qubits, result)
        hadamard_transform(result)
        
        # Three layers for better balance
        balanced_cost(result)
        balanced_mixer(result)
        
        balanced_cost(result)
        balanced_mixer(result)
        
        # Final light cost layer
        gamma_final = 0.4
        for i in range(result.len):
            RZ(-gamma_final, result[i])
    
    return create_model(main)

def test_basic_circuits():
    """Test that all circuit types can be synthesized"""
    
    print("Testing circuit synthesis...")
    
    try:
        # Test 0: Ultra-simple circuit
        print("0. Testing ultra-simple circuit...")
        ultra_model = create_ultra_simple_circuit(3)
        ultra_qprog = synthesize(ultra_model)
        print("   ✓ Ultra-simple circuit synthesis successful")
        
        # Test 1: Minimal QAOA
        print("1. Testing minimal QAOA...")
        minimal_model = create_minimal_qaoa_circuit(3)
        minimal_qprog = synthesize(minimal_model)
        print("   ✓ Minimal QAOA synthesis successful")
        
        # Test 2: Fixed parameter QAOA  
        print("2. Testing fixed parameter QAOA...")
        fixed_model = create_fixed_param_qaoa(4, [0.8, 0.6, 0.4, 0.2])
        fixed_qprog = synthesize(fixed_model)
        print("   ✓ Fixed parameter QAOA synthesis successful")
        
        # Test 3: Balanced selection circuit
        print("3. Testing balanced selection circuit...")
        balanced_model = create_balanced_selection_circuit(4, 3)
        balanced_qprog = synthesize(balanced_model)
        print("   ✓ Balanced selection circuit synthesis successful")
        
        # Test 4: Multi-select circuit
        print("4. Testing multi-select circuit...")
        multi_model = create_multi_select_circuit(4)
        multi_qprog = synthesize(multi_model)
        print("   ✓ Multi-select circuit synthesis successful")
        
        # Test 5: Simple execution
        print("5. Testing circuit execution...")
        job = execute(ultra_qprog)  # Use simplest circuit for execution test
        result = job.result()[0].value
        print("   ✓ Circuit execution successful")
        
        # Access results properly based on Classiq SDK
        if hasattr(result, 'counts'):
            # Method 1: Raw counts (dictionary)
            counts = result.counts
            print(f"   Raw counts sample: {dict(list(counts.items())[:3])}")
        elif hasattr(result, 'parsed_counts'):
            # Method 2: Parsed counts (list of objects)
            parsed_counts = result.parsed_counts
            if len(parsed_counts) > 0:
                sample_states = []
                for i, state_result in enumerate(parsed_counts[:3]):
                    if hasattr(state_result, 'state'):
                        sample_states.append(state_result.state)
                    else:
                        sample_states.append(str(state_result))
                print(f"   Parsed states sample: {sample_states}")
        else:
            print("   Results structure (no standard counts found):")
            print(f"   Result type: {type(result)}")
            print(f"   Available attributes: {[attr for attr in dir(result) if not attr.startswith('_')]}")
        
        return True
        
    except Exception as e:
        print(f"Circuit test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_basic_circuits()