import argparse, hashlib, json, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
REPO='BatuhanSimsek/BUS-Hierarchical-ResNet34'
NAME='T06_Final_Hybrid.pt'
def main():
 p=argparse.ArgumentParser(); p.add_argument('--image',type=Path); p.add_argument('--weights',type=Path); p.add_argument('--metrics-only',action='store_true'); a=p.parse_args()
 out=ROOT/'outputs'; out.mkdir(exist_ok=True)
 subprocess.run([sys.executable,str(ROOT/'M5/reproduce_m5.py'),'--archives',str(ROOT/'M3'),str(ROOT/'M4'),'--out',str(out/'audit_results.json')],check=True)
 if a.metrics_only:return
 from huggingface_hub import hf_hub_download
 path=a.weights or Path(hf_hub_download(repo_id=REPO,filename=NAME))
 with path.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
 if digest!=(ROOT/'M3/weights_sha256.txt').read_text().strip(): raise ValueError('Weight SHA-256 mismatch; refusing to load.')
 sys.path.insert(0,str(ROOT/'M3'))
 from inference import Hybrid
 from PIL import Image
 image=a.image or Image.new('RGB',(224,224),(128,128,128))
 result=Hybrid(path,'cpu').predict(image)
 result['input']=str(a.image) if a.image else 'Synthetic gray image; smoke test only, no clinical meaning'
 (out/'prediction.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
if __name__=='__main__':main()
