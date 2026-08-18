# V9.1 installation hotfix

- Removed the legacy `seqeval` setup.py dependency.
- Added built-in BIO/BILOU entity metrics.
- Added a binary-wheel-only installer with Python 3.10-3.12 validation.
- Made `faiss-cpu` optional; NumPy RAG fallback remains enabled.
- Removed quiet pip output so the failing package is visible.
