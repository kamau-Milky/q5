"""Quick test of the search APIs."""
import sys
sys.path.insert(0, ".")

from nodes.crawling_node import _search_openalex, _search_arxiv, _search_semantic_scholar

print("=" * 60)
print("Testing OpenAlex...")
results = _search_openalex("algorithmic trading strategy", 3)
print(f"OpenAlex: {len(results)} results")
for r in results:
    print(f"  - {r['title'][:80]}")
    print(f"    URL: {r.get('source_url', 'N/A')[:60]}")
    print(f"    PDF: {r.get('pdf_url', 'N/A')[:60]}")
    print()

print("=" * 60)
print("Testing arXiv...")
results2 = _search_arxiv("algorithmic trading", 3)
print(f"arXiv: {len(results2)} results")
for r in results2:
    print(f"  - {r['title'][:80]}")
    print(f"    URL: {r.get('source_url', 'N/A')[:60]}")
    print(f"    PDF: {r.get('pdf_url', 'N/A')[:60]}")
    print()

print("=" * 60)
print("Testing Semantic Scholar...")
results3 = _search_semantic_scholar("quantitative trading strategy", 3)
print(f"Semantic Scholar: {len(results3)} results")
for r in results3:
    print(f"  - {r['title'][:80]}")
    print(f"    URL: {r.get('source_url', 'N/A')[:60]}")
    print(f"    PDF: {r.get('pdf_url', 'N/A')[:60]}")
    print()
