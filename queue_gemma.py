"""Queue the next ~N% of each folder (images EmbeddingGemma hasn't embedded yet) for embed_gemma.py.
Usage: python queue_gemma.py [percent_of_each_folder=20]"""
import random, sqlite3, sys, collections
from common import META, HERE
import os
pct = float(sys.argv[1]) / 100 if len(sys.argv) > 1 else 0.20
m = sqlite3.connect(META)
g = sqlite3.connect(os.path.join(HERE, "emb_gemma.db"))
g.execute("CREATE TABLE IF NOT EXISTS emb (id INTEGER PRIMARY KEY, vec BLOB)")
done = {r[0] for r in g.execute("SELECT id FROM emb")}
tot, by = collections.Counter(), collections.defaultdict(list)
for i, f in m.execute("SELECT id, folder FROM images"):
    tot[f] += 1
    if i not in done: by[f].append(i)
rng, pick = random.Random(99), []
for f in sorted(by):
    k = max(1, round(pct * tot[f]))                      # pct of the folder's total, taken from what is still missing
    pick += rng.sample(sorted(by[f]), min(k, len(by[f])))
rng.shuffle(pick)
m.execute("DROP TABLE IF EXISTS gemma_queue"); m.execute("CREATE TABLE gemma_queue (ord INTEGER PRIMARY KEY, id INTEGER)")
m.executemany("INSERT INTO gemma_queue VALUES (?,?)", list(enumerate(pick))); m.commit()
print(f"queued {len(pick)} images from {len(by)} folders")
