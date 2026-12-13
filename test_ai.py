# test_ai.py - check that your AI key and model work (no camera needed)
import sys
import time
from ai.model_generator import ModelGenerator

name = " ".join(sys.argv[1:]) or "wooden chair"
print("Building:", name)

g = ModelGenerator()
g.request(name)
while True:
    r = g.poll()
    if r:
        break
    time.sleep(0.3)

_, model, err = r
if err:
    print("ERROR:", err)
else:
    print(f"OK: {model.name} | {model.triangle_count} triangles")
