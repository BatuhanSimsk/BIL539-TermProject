import numpy as np
import torch
from torch import nn
from torchvision import models
from PIL import Image

def preprocess(image):
    if not isinstance(image,Image.Image): image=Image.open(image)
    a=np.asarray(image.convert('RGB').resize((224,224),Image.Resampling.BILINEAR)).copy()
    x=torch.from_numpy(a).permute(2,0,1).float()/255
    return ((x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]).unsqueeze(0)

def make_model(state,device):
    net=models.resnet34(weights=None); net.fc=nn.Sequential(nn.Dropout(.25),nn.Linear(net.fc.in_features,2)); net.load_state_dict(state,strict=True); return net.to(device).eval()

class Hybrid:
    def __init__(self,path,device=None):
        self.device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        pack=torch.load(path,map_location='cpu',weights_only=True); self.models={k:make_model(v,self.device) for k,v in pack['states'].items()}
    @torch.inference_mode()
    def predict(self,image):
        x=preprocess(image).to(self.device); p={}
        for branch in 'SBM':
            nets=[v for k,v in self.models.items() if (k[0] if k[0] in 'SB' else 'M')==branch]
            p[branch]=float(np.mean([v(x).float().softmax(1)[0,1].item() for v in nets]))
        s,b,m=[p[k] for k in 'SBM']; d=2+int(m>=.5) if s>=.5 else int(b>=.5); q=[(1-s)*(1-b),(1-s)*b,s*(1-m),s*m]
        return dict(label=['FA','Cyst','IDC-NST','MC'][d],index=d,branch_probabilities=p,leaf_probabilities=q,confidence=q[d])
