import argparse, json
from inference import Hybrid
p=argparse.ArgumentParser(); p.add_argument("image"); p.add_argument("--weights",default="T06_Final_Hybrid.pt"); p.add_argument("--device",default=None); a=p.parse_args()
print(json.dumps(Hybrid(a.weights,a.device).predict(a.image),indent=2))
