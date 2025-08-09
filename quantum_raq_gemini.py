"""
Final step: Quantum-Enhanced RAG with Gemini API (Updated with Official SDK)
Takes quantum-selected snippets and generates responses with contradiction detection
"""
import json
import os
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import time

@dataclass
class Snippet:
    text: str
    source: str
    topic: str
    snippet_id: int

class QuantumRAGWithGemini:
    def __init__(self, data_dir: str = "data", api_key: Optional[str] = None):
        self.data_dir = Path(data_dir)
        
        # Import and setup Google GenAI SDK
        try:
            from google import genai
            from google.genai import types
            self.genai = genai
            self.types = types
        except ImportError:
            print("❌ Google GenAI SDK not installed!")
            print("📦 Install with: pip install google-genai")
            raise ImportError("google-genai package required")
        
        # Get API key (official SDK automatically picks up GEMINI_API_KEY or GOOGLE_API_KEY)
        self.api_key = api_key or os.getenv('GEMINI_API_KEY') or os.getenv('GOOGLE_API_KEY')
        
        if not self.api_key:
            print("🔑 GEMINI API KEY SETUP GUIDE:")
            print("━" * 50)
            print("1. Get FREE API key: https://makersuite.google.com/app/apikey")
            print()
            print("2. SET PERMANENTLY (choose your system):")
            print()
            print("   🐧 LINUX/WSL:")
            print("   echo 'export GEMINI_API_KEY=\"your-api-key-here\"' >> ~/.bashrc")
            print("   source ~/.bashrc")
            print()
            print("   🍎 MAC (Bash):")
            print("   echo 'export GEMINI_API_KEY=\"your-api-key-here\"' >> ~/.bash_profile")
            print("   source ~/.bash_profile")
            print()
            print("   🍎 MAC (Zsh - default):")
            print("   echo 'export GEMINI_API_KEY=\"your-api-key-here\"' >> ~/.zshrc")
            print("   source ~/.zshrc")
            print()
            print("   🪟 WINDOWS (PowerShell):")
            print("   [Environment]::SetEnvironmentVariable('GEMINI_API_KEY', 'your-api-key-here', 'User')")
            print()
            print("3. Restart your terminal and re-run this script")
            raise ValueError("Gemini API key required")
        
        # Initialize Gemini client
        try:
            self.client = self.genai.Client(api_key=self.api_key)
            print("✅ Quantum-Enhanced RAG with Gemini initialized!")
        except Exception as e:
            print(f"❌ Failed to initialize Gemini client: {e}")
            raise
    
    def load_quantum_results(self, filename: str = "quantum_rag_final.json") -> Dict:
        """Load quantum optimization results"""
        result_file = self.data_dir / filename
        
        if not result_file.exists():
            raise FileNotFoundError(f"Quantum results not found: {result_file}")
        
        with open(result_file, 'r') as f:
            results = json.load(f)
        
        print(f"📊 Loaded quantum results: {results['method']} selected {results['num_selected']} snippets")
        return results
    
    def call_gemini_api(self, prompt: str, max_retries: int = 3) -> str:
        """Call Gemini API using official SDK with retry logic"""
        
        for attempt in range(max_retries):
            try:
                # Use official SDK with proper configuration
                response = self.client.models.generate_content(
                    model='gemini-2.5-flash',  # Latest model
                    contents=prompt,
                    config=self.types.GenerateContentConfig(
                        temperature=0.1,  # Low temperature for factual responses
                        max_output_tokens=2048,
                        top_k=40,
                        top_p=0.95,
                    )
                )
                
                if response.text:
                    return response.text.strip()
                else:
                    raise Exception("No response content generated")
                    
            except Exception as e:
                error_msg = str(e)
                
                # Handle rate limiting
                if "429" in error_msg or "rate" in error_msg.lower():
                    wait_time = 2 ** attempt
                    print(f"⏳ Rate limited, waiting {wait_time}s...")
                    time.sleep(wait_time)
                    continue
                
                # Handle other errors
                if attempt == max_retries - 1:
                    raise Exception(f"Gemini API error: {error_msg}")
                print(f"⚠️ {error_msg}, retrying...")
                time.sleep(1)
        
        raise Exception("Failed to get response after all retries")
    
    def create_enhanced_rag_prompt(self, query: str, snippets: List[Dict], quantum_method: str) -> str:
        """Create comprehensive RAG prompt with contradiction detection"""
        
        # Build snippet context
        snippet_context = ""
        for i, snippet in enumerate(snippets, 1):
            snippet_context += f"\n--- SOURCE {i}: {snippet['source']} (Topic: {snippet['topic']}) ---\n"
            snippet_context += f"{snippet['text']}\n"
        
        prompt = f"""You are an advanced AI assistant analyzing quantum-optimized, diverse information sources to provide comprehensive answers with source analysis.

QUERY: {query}

QUANTUM-SELECTED SOURCES (Selected using {quantum_method} for optimal diversity):
{snippet_context}

INSTRUCTIONS:
Please provide a comprehensive response that includes:

1. **MAIN ANSWER**: Address the user's query using information from the provided sources. Synthesize the information to give a complete, nuanced answer.

2. **SOURCE ANALYSIS**: For each source, briefly note:
   - What unique information it contributes
   - Its perspective or approach to the topic
   - How it complements or differs from other sources

3. **CONTRADICTIONS & DISAGREEMENTS**: Identify any:
   - Direct contradictions between sources
   - Different perspectives or interpretations
   - Areas where sources provide conflicting information
   - Gaps where sources might be incomplete

4. **CONFIDENCE ASSESSMENT**: 
   - Which aspects of your answer are well-supported by multiple sources
   - Which aspects rely on single sources
   - What important questions remain unanswered

5. **QUANTUM ADVANTAGE**: Comment on how the diverse source selection (chosen via quantum optimization for minimal redundancy) affects the quality and completeness of the answer.

Format your response clearly with headers for each section. Be precise about which source supports each claim and highlight any uncertainties or limitations in the available information."""

        return prompt
    
    def process_quantum_rag_query(self, query: str, quantum_results_file: str = "quantum_rag_final.json") -> Dict:
        """Complete quantum-enhanced RAG pipeline"""
        
        print(f"\n🔮 QUANTUM-ENHANCED RAG PROCESSING")
        print(f"Query: {query}")
        print("=" * 60)
        
        # Load quantum results
        print("📊 Loading quantum optimization results...")
        quantum_results = self.load_quantum_results(quantum_results_file)
        
        snippets = quantum_results['selected_snippets']
        method = quantum_results['method']
        
        if not snippets:
            raise ValueError("No snippets found in quantum results")
        
        print(f"✅ Loaded {len(snippets)} quantum-selected snippets")
        print(f"🔬 Quantum method used: {method}")
        
        # Create enhanced prompt
        print("🧠 Creating enhanced RAG prompt...")
        prompt = self.create_enhanced_rag_prompt(query, snippets, method)
        
        # Get LLM response
        print("🤖 Querying Gemini for enhanced response...")
        try:
            llm_response = self.call_gemini_api(prompt)
            print("✅ Received comprehensive response from Gemini")
        except Exception as e:
            print(f"❌ Gemini API error: {e}")
            raise
        
        # Create comprehensive result
        result = {
            'query': query,
            'quantum_method': method,
            'num_sources': len(snippets),
            'quantum_metrics': {
                'relevance_score': quantum_results.get('relevance_score', 0),
                'redundancy_penalty': quantum_results.get('redundancy_penalty', 0),
                'total_cost': quantum_results.get('total_cost', 0)
            },
            'sources': [
                {
                    'id': i+1,
                    'source': snippet['source'],
                    'topic': snippet['topic'],
                    'text': snippet['text'][:200] + "..." if len(snippet['text']) > 200 else snippet['text']
                }
                for i, snippet in enumerate(snippets)
            ],
            'enhanced_response': llm_response,
            'prompt_used': prompt,
            'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
        }
        
        return result
    
    def save_rag_results(self, result: Dict, filename: str = "quantum_rag_complete.json"):
        """Save complete RAG results"""
        
        output_file = self.data_dir / filename
        
        with open(output_file, 'w') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        
        print(f"💾 Complete results saved to: {output_file}")
    
    def display_results(self, result: Dict):
        """Display formatted results"""
        
        print(f"\n🎯 QUANTUM-ENHANCED RAG RESULTS")
        print("=" * 60)
        print(f"Query: {result['query']}")
        print(f"Quantum Method: {result['quantum_method']}")
        print(f"Sources Analyzed: {result['num_sources']}")
        print(f"Relevance Score: {result['quantum_metrics']['relevance_score']:.4f}")
        print(f"Redundancy Penalty: {result['quantum_metrics']['redundancy_penalty']:.4f}")
        print()
        
        print("📚 QUANTUM-SELECTED SOURCES:")
        for source in result['sources']:
            print(f"{source['id']}. {source['source']} ({source['topic']})")
            print(f"   {source['text']}")
            print()
        
        print("🤖 ENHANCED RESPONSE WITH CONTRADICTION ANALYSIS:")
        print("-" * 60)
        print(result['enhanced_response'])
        print()
        
        print(f"⏰ Generated at: {result['timestamp']}")
    
    def run_demo_queries(self):
        """Run demo queries to test the system"""
        
        demo_queries = [
            "What is quantum entanglement and how does it work in quantum computing?",
            "How does machine learning work and what are its applications?",
            "What are the effects of climate change on ocean systems?",
            "What are the applications and ethics of genetic engineering?"
        ]
        
        print("\n🚀 QUANTUM-ENHANCED RAG DEMO")
        print("=" * 60)
        
        for i, query in enumerate(demo_queries, 1):
            try:
                print(f"\n🔍 Demo Query {i}/{len(demo_queries)}")
                result = self.process_quantum_rag_query(query)
                self.display_results(result)
                self.save_rag_results(result, f"demo_result_{i}.json")
                
                if i < len(demo_queries):
                    print("\n⏳ Waiting before next query...")
                    time.sleep(2)  # Rate limiting
                    
            except Exception as e:
                print(f"❌ Error processing query {i}: {e}")
                continue
        
        print(f"\n✅ Demo complete! Check {self.data_dir} for saved results.")

def main():
    """Main execution function"""
    
    print("🎯 QUANTUM-ENHANCED RAG WITH GEMINI")
    print("=" * 60)
    
    # Check for dependencies
    try:
        from google import genai
    except ImportError:
        print("❌ Missing dependencies!")
        print("📦 Install with: pip install google-genai")
        return
    
    # Check for API key
    api_key = os.getenv('GEMINI_API_KEY') or os.getenv('GOOGLE_API_KEY')
    if not api_key:
        print("❌ Missing Gemini API key! See setup instructions above.")
        return
    
    try:
        # Initialize RAG system
        rag_system = QuantumRAGWithGemini()
        
        # Check if quantum results exist
        quantum_file = Path("data/quantum_rag_final.json")
        if not quantum_file.exists():
            print("❌ No quantum results found!")
            print("💡 Run the quantum optimization first (quantum_rag_main.py)")
            return
        
        # Interactive mode
        print("\n🎮 INTERACTIVE MODE")
        print("Enter your query (or 'demo' for demo queries, 'quit' to exit):")
        
        while True:
            query = input("\n❓ Your query: ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            elif query.lower() == 'demo':
                rag_system.run_demo_queries()
                continue
            elif not query:
                print("Please enter a query or 'demo'")
                continue
            
            try:
                result = rag_system.process_quantum_rag_query(query)
                rag_system.display_results(result)
                rag_system.save_rag_results(result)
                
            except Exception as e:
                print(f"❌ Error: {e}")
                continue
    
    except Exception as e:
        print(f"❌ System error: {e}")

if __name__ == "__main__":
    main()
    
    def create_enhanced_rag_prompt(self, query: str, snippets: List[Dict], quantum_method: str) -> str:
        """Create comprehensive RAG prompt with contradiction detection"""
        
        # Build snippet context
        snippet_context = ""
        for i, snippet in enumerate(snippets, 1):
            snippet_context += f"\n--- SOURCE {i}: {snippet['source']} (Topic: {snippet['topic']}) ---\n"
            snippet_context += f"{snippet['text']}\n"
        
        prompt = f"""You are an advanced AI assistant analyzing quantum-optimized, diverse information sources to provide comprehensive answers with source analysis.

QUERY: {query}

QUANTUM-SELECTED SOURCES (Selected using {quantum_method} for optimal diversity):
{snippet_context}

INSTRUCTIONS:
Please provide a comprehensive response that includes:

1. MAIN ANSWER: Address the user's query using information from the provided sources. Synthesize the information to give a complete, nuanced answer.

2. SOURCE ANALYSIS: For each source, briefly note:
   - What unique information it contributes
   - Its perspective or approach to the topic
   - How it complements or differs from other sources

3. CONTRADICTIONS & DISAGREEMENTS: Identify any:
   - Direct contradictions between sources
   - Different perspectives or interpretations
   - Areas where sources provide conflicting information
   - Gaps where sources might be incomplete

4. CONFIDENCE ASSESSMENT: 
   - Which aspects of your answer are well-supported by multiple sources
   - Which aspects rely on single sources
   - What important questions remain unanswered

5. QUANTUM ADVANTAGE: Comment on how the diverse source selection (chosen via quantum optimization for minimal redundancy) affects the quality and completeness of the answer.

Format your response clearly with headers for each section. Be precise about which source supports each claim and highlight any uncertainties or limitations in the available information."""

        return prompt
    
    def process_quantum_rag_query(self, query: str, quantum_results_file: str = "quantum_rag_final.json") -> Dict:
        """Complete quantum-enhanced RAG pipeline"""
        
        print(f"\n🔮 QUANTUM-ENHANCED RAG PROCESSING")
        print(f"Query: {query}")
        print("=" * 60)
        
        # Load quantum results
        print("📊 Loading quantum optimization results...")
        quantum_results = self.load_quantum_results(quantum_results_file)
        
        snippets = quantum_results['selected_snippets']
        method = quantum_results['method']
        
        if not snippets:
            raise ValueError("No snippets found in quantum results")
        
        print(f"✅ Loaded {len(snippets)} quantum-selected snippets")
        print(f"🔬 Quantum method used: {method}")
        
        # Create enhanced prompt
        print("🧠 Creating enhanced RAG prompt...")
        prompt = self.create_enhanced_rag_prompt(query, snippets, method)
        
        # Get LLM response
        print("🤖 Querying Gemini for enhanced response...")
        try:
            llm_response = self.call_gemini_api(prompt)
            print("✅ Received comprehensive response from Gemini")
        except Exception as e:
            print(f"❌ Gemini API error: {e}")
            raise
        
        # Create comprehensive result
        result = {
            'query': query,
            'quantum_method': method,
            'num_sources': len(snippets),
            'quantum_metrics': {
                'relevance_score': quantum_results.get('relevance_score', 0),
                'redundancy_penalty': quantum_results.get('redundancy_penalty', 0),
                'total_cost': quantum_results.get('total_cost', 0)
            },
            'sources': [
                {
                    'id': i+1,
                    'source': snippet['source'],
                    'topic': snippet['topic'],
                    'text': snippet['text'][:200] + "..." if len(snippet['text']) > 200 else snippet['text']
                }
                for i, snippet in enumerate(snippets)
            ],
            'enhanced_response': llm_response,
            'prompt_used': prompt,
            'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
        }
        
        return result
    
    def save_rag_results(self, result: Dict, filename: str = "quantum_rag_complete.json"):
        """Save complete RAG results"""
        
        output_file = self.data_dir / filename
        
        with open(output_file, 'w') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        
        print(f"💾 Complete results saved to: {output_file}")
    
    def display_results(self, result: Dict):
        """Display formatted results"""
        
        print(f"\n🎯 QUANTUM-ENHANCED RAG RESULTS")
        print("=" * 60)
        print(f"Query: {result['query']}")
        print(f"Quantum Method: {result['quantum_method']}")
        print(f"Sources Analyzed: {result['num_sources']}")
        print(f"Relevance Score: {result['quantum_metrics']['relevance_score']:.4f}")
        print(f"Redundancy Penalty: {result['quantum_metrics']['redundancy_penalty']:.4f}")
        print()
        
        print("📚 QUANTUM-SELECTED SOURCES:")
        for source in result['sources']:
            print(f"{source['id']}. {source['source']} ({source['topic']})")
            print(f"   {source['text']}")
            print()
        
        print("🤖 ENHANCED RESPONSE WITH CONTRADICTION ANALYSIS:")
        print("-" * 60)
        print(result['enhanced_response'])
        print()
        
        print(f"⏰ Generated at: {result['timestamp']}")
    
    def run_demo_queries(self):
        """Run demo queries to test the system"""
        
        demo_queries = [
            "What is quantum entanglement and how does it work in quantum computing?",
            "How does machine learning work and what are its applications?",
            "What are the effects of climate change on ocean systems?",
            "What are the applications and ethics of genetic engineering?"
        ]
        
        print("\n🚀 QUANTUM-ENHANCED RAG DEMO")
        print("=" * 60)
        
        for i, query in enumerate(demo_queries, 1):
            try:
                print(f"\n🔍 Demo Query {i}/{len(demo_queries)}")
                result = self.process_quantum_rag_query(query)
                self.display_results(result)
                self.save_rag_results(result, f"demo_result_{i}.json")
                
                if i < len(demo_queries):
                    print("\n⏳ Waiting before next query...")
                    time.sleep(2)  # Rate limiting
                    
            except Exception as e:
                print(f"❌ Error processing query {i}: {e}")
                continue
        
        print(f"\n✅ Demo complete! Check {self.data_dir} for saved results.")

def main():
    """Main execution function"""
    
    print("🎯 QUANTUM-ENHANCED RAG WITH GEMINI")
    print("=" * 60)
    
    # Check for API key
    api_key = os.getenv('GEMINI_API_KEY')
    if not api_key:
        print("❌ Missing Gemini API key!")
        print("\n🔧 Setup Instructions:")
        print("1. Get free API key: https://makersuite.google.com/app/apikey")
        print("2. Set environment variable:")
        print("   export GEMINI_API_KEY='your-api-key-here'")
        print("3. Re-run this script")
        return
    
    try:
        # Initialize RAG system
        rag_system = QuantumRAGWithGemini()
        
        # Check if quantum results exist
        quantum_file = Path("data/quantum_rag_final.json")
        if not quantum_file.exists():
            print("❌ No quantum results found!")
            print("💡 Run the quantum optimization first (quantum_rag_main.py)")
            return
        
        # Interactive mode
        print("\n🎮 INTERACTIVE MODE")
        print("Enter your query (or 'demo' for demo queries, 'quit' to exit):")
        
        while True:
            query = input("\n❓ Your query: ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            elif query.lower() == 'demo':
                rag_system.run_demo_queries()
                continue
            elif not query:
                print("Please enter a query or 'demo'")
                continue
            
            try:
                result = rag_system.process_quantum_rag_query(query)
                rag_system.display_results(result)
                rag_system.save_rag_results(result)
                
            except Exception as e:
                print(f"❌ Error: {e}")
                continue
    
    except Exception as e:
        print(f"❌ System error: {e}")

if __name__ == "__main__":
    main()