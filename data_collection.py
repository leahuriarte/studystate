import wikipedia
import requests
from bs4 import BeautifulSoup
import nltk
nltk.download()
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
import string
from rank_bm25 import BM25Okapi
import pickle
import json
from typing import List, Dict, Tuple
import re
from dataclasses import dataclass
from pathlib import Path

@dataclass
class Snippet:
    text: str
    source: str
    topic: str
    snippet_id: int

class QuantumRAGDataPrep:
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        # Download NLTK data if needed
        try:
            stopwords.words('english')
        except:
            nltk.download('stopwords')
            nltk.download('punkt')
            nltk.download('punkt_tab')
        
        self.stop_words = set(stopwords.words('english'))
        self.snippets = []
        self.bm25 = None
        
    def collect_wikipedia_articles(self, topics: List[str], articles_per_topic: int = 5) -> List[Dict]:
        """Collect Wikipedia articles on specified topics"""
        articles = []
        
        for topic in topics:
            print(f"Collecting articles for topic: {topic}")
            try:
                # Search for articles related to topic
                search_results = wikipedia.search(topic, results=articles_per_topic)
                
                for title in search_results:
                    try:
                        page = wikipedia.page(title)
                        articles.append({
                            'title': page.title,
                            'content': page.content,
                            'url': page.url,
                            'topic': topic,
                            'source': 'wikipedia'
                        })
                        print(f"  Added: {page.title}")
                    except wikipedia.exceptions.DisambiguationError as e:
                        # Try the first option
                        try:
                            page = wikipedia.page(e.options[0])
                            articles.append({
                                'title': page.title,
                                'content': page.content,
                                'url': page.url,
                                'topic': topic,
                                'source': 'wikipedia'
                            })
                            print(f"  Added (disambiguated): {page.title}")
                        except:
                            continue
                    except:
                        continue
                        
            except Exception as e:
                print(f"Error collecting articles for {topic}: {e}")
                
        return articles
    
    def collect_openstax_content(self) -> List[Dict]:
        """Collect OpenStax textbook content (simplified example)"""
        # This is a simplified example - you'd want to use their API or scrape more systematically
        openstax_books = [
            {
                'title': 'Biology 2e',
                'url': 'https://openstax.org/books/biology-2e/pages/1-introduction',
                'topic': 'biology'
            },
            {
                'title': 'Chemistry 2e', 
                'url': 'https://openstax.org/books/chemistry-2e/pages/1-introduction',
                'topic': 'chemistry'
            }
        ]
        
        articles = []
        for book in openstax_books:
            try:
                response = requests.get(book['url'])
                soup = BeautifulSoup(response.content, 'html.parser')
                
                # Extract text content (this is very basic - you'd want more sophisticated extraction)
                content_divs = soup.find_all('div', class_=['os-text', 'text'])
                content = ' '.join([div.get_text() for div in content_divs])
                
                if content:
                    articles.append({
                        'title': book['title'],
                        'content': content,
                        'url': book['url'],
                        'topic': book['topic'],
                        'source': 'openstax'
                    })
                    print(f"Added OpenStax book: {book['title']}")
                    
            except Exception as e:
                print(f"Error collecting {book['title']}: {e}")
                
        return articles
    
    def chunk_content(self, articles: List[Dict], chunk_size: int = 3) -> List[Snippet]:
        """Break articles into sentence chunks"""
        snippets = []
        snippet_id = 0
        
        for article in articles:
            # Tokenize into sentences
            sentences = sent_tokenize(article['content'])
            
            # Create overlapping chunks
            for i in range(0, len(sentences), chunk_size - 1):  # Overlap by 1 sentence
                chunk_sentences = sentences[i:i + chunk_size]
                chunk_text = ' '.join(chunk_sentences)
                
                # Skip very short chunks
                if len(chunk_text.split()) < 10:
                    continue
                    
                snippet = Snippet(
                    text=chunk_text,
                    source=f"{article['source']}: {article['title']}",
                    topic=article['topic'],
                    snippet_id=snippet_id
                )
                snippets.append(snippet)
                snippet_id += 1
                
        return snippets
    
    def preprocess_text(self, text: str) -> List[str]:
        """Preprocess text for BM25"""
        # Convert to lowercase
        text = text.lower()
        
        # Remove punctuation and tokenize
        text = text.translate(str.maketrans('', '', string.punctuation))
        tokens = word_tokenize(text)
        
        # Remove stopwords
        tokens = [token for token in tokens if token not in self.stop_words and len(token) > 2]
        
        return tokens
    
    def build_bm25_index(self, snippets: List[Snippet]) -> BM25Okapi:
        """Build BM25 index from snippets"""
        print("Building BM25 index...")
        
        # Preprocess all snippet texts
        tokenized_snippets = []
        for snippet in snippets:
            tokens = self.preprocess_text(snippet.text)
            tokenized_snippets.append(tokens)
        
        # Build BM25 index
        bm25 = BM25Okapi(tokenized_snippets)
        
        print(f"BM25 index built with {len(snippets)} snippets")
        return bm25
    
    def save_data(self, snippets: List[Snippet], bm25: BM25Okapi):
        """Save processed data"""
        # Save snippets
        snippets_data = [
            {
                'text': s.text,
                'source': s.source,
                'topic': s.topic,
                'snippet_id': s.snippet_id
            }
            for s in snippets
        ]
        
        with open(self.data_dir / 'snippets.json', 'w') as f:
            json.dump(snippets_data, f, indent=2)
        
        # Save BM25 index
        with open(self.data_dir / 'bm25_index.pkl', 'wb') as f:
            pickle.dump(bm25, f)
            
        print(f"Data saved to {self.data_dir}")
    
    def load_data(self) -> Tuple[List[Snippet], BM25Okapi]:
        """Load processed data"""
        # Load snippets
        with open(self.data_dir / 'snippets.json', 'r') as f:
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
        
        # Load BM25 index
        with open(self.data_dir / 'bm25_index.pkl', 'rb') as f:
            bm25 = pickle.load(f)
            
        return snippets, bm25
    
    def search(self, query: str, top_k: int = 60) -> List[Tuple[Snippet, float]]:
        """Search using BM25"""
        if self.bm25 is None:
            raise ValueError("BM25 index not loaded. Call load_data() first.")
        
        # Preprocess query
        query_tokens = self.preprocess_text(query)
        
        # Get BM25 scores
        scores = self.bm25.get_scores(query_tokens)
        
        # Get top-k results
        top_indices = scores.argsort()[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # Only include positive scores
                results.append((self.snippets[idx], scores[idx]))
        
        return results

# Example usage
if __name__ == "__main__":
    # Initialize data prep
    data_prep = QuantumRAGDataPrep()
    
    # Define topics to collect
    topics = [
        "quantum computing",
        "machine learning", 
        "climate change",
        "genetics",
        "renewable energy",
        "artificial intelligence",
        "neuroscience",
        "astronomy"
    ]
    
    # Collect data
    print("Collecting Wikipedia articles...")
    wiki_articles = data_prep.collect_wikipedia_articles(topics, articles_per_topic=3)
    
    print("Collecting OpenStax content...")
    openstax_articles = data_prep.collect_openstax_content()
    
    # Combine all articles
    all_articles = wiki_articles + openstax_articles
    print(f"Total articles collected: {len(all_articles)}")
    
    # Create snippets
    print("Creating snippets...")
    snippets = data_prep.chunk_content(all_articles)
    print(f"Total snippets created: {len(snippets)}")
    
    # Build BM25 index
    bm25 = data_prep.build_bm25_index(snippets)
    
    # Save everything
    data_prep.snippets = snippets
    data_prep.bm25 = bm25
    data_prep.save_data(snippets, bm25)
    
    # Test search
    print("\nTesting search...")
    results = data_prep.search("What is quantum entanglement?", top_k=5)
    for snippet, score in results:
        print(f"Score: {score:.3f}")
        print(f"Source: {snippet.source}")
        print(f"Text: {snippet.text[:200]}...")
        print("-" * 50)