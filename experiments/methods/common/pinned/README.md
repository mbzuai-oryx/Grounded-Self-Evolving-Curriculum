# Pinned scoring sources (copies)
- mcq_extract.py: byte copy of runs/multibackbone_scale_20260922_001/evaluation/official_metrics/mcq_extract.py
  (lmms-eval 14b9c079873445a039a3eb822d5b30fa595d0f9b, sha256 de9e4d6cb162ac2b94c5df5c062df125c4b776ba5a4711aa8f02ae9886feee0a).
  That evaluation folder exists only on the dev box; this copy lets train.py (--solver_label final) use the same
  extractor on LUMI. train.py checks the sha256 before loading it. Added 23 Nov 2026.
