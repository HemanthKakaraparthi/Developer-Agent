import chromadb, json
from pathlib import Path

client = chromadb.PersistentClient(path=str(Path('chromadb_store')))

cols = client.list_collections()
print('Collections:', [c.name for c in cols])

try:
    col = client.get_collection('repo_ui')
    print(f'repo_ui has {col.count()} entries')
    
    results = col.query(
        query_texts=['Add About tab to the authenticated dashboard. Add a new top-level navigation tab labelled About in the authenticated dashboard tab bar'],
        n_results=10
    )
    
    print('\n=== Top 10 RAG results ===')
    for i in range(len(results['ids'][0])):
        meta = results['metadatas'][0][i]
        dist = results['distances'][0][i] if results.get('distances') else '?'
        doc_preview = results['documents'][0][i][:100].replace(chr(10), ' ')
        fname = meta.get('file', '?')
        name = meta.get('name', '?')
        typ = meta.get('type', '?')
        print(f'{i+1}. [{dist:.3f}] {fname} :: {name} ({typ}) -- {doc_preview}...')
except Exception as e:
    print(f'Error: {e}')

print('\n=== Checking key files ===')
for fname in ['src/components/dashboardLayout.tsx', 'src/_config/index.ts', 'src/_config/privateRoutes.tsx', 'src/components/dashboardTabElement.tsx']:
    try:
        found = col.get(where={'file': fname})
        count = len(found['ids']) if found['ids'] else 0
        names = [m.get('name','?') for m in found['metadatas']] if count > 0 else []
        print(f'  {fname}: {count} entries - {names}')
    except Exception as e:
        print(f'  {fname}: error - {e}')
