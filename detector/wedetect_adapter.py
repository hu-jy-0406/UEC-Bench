import sys,hashlib
from pathlib import Path
import numpy as np
import torch
source=Path(__file__).resolve().parent/'WeDetect/wedetect_anything'
sys.path.insert(0,str(source))
from models import SimpleYOLOWorldProposalDetector,VisionProposalDeployModel,load_proposal_checkpoint,get_head_scale_bias
from infer_anything import letterbox,proposal_nms,rescale,np_sigmoid,build_level_constants
from prompt_free_vocab import prompt_free_name
class Detector:
 def __init__(self,weights,device):
  self.device=device
  detector=SimpleYOLOWorldProposalDetector('base')
  load_proposal_checkpoint(detector,str(weights))
  scales,biases=get_head_scale_bias(detector)
  self.scales,self.biases=build_level_constants(dict(grid_size=[6400,1600,400],logit_scale_exp=scales,bias=biases))
  self.model=VisionProposalDeployModel(detector,img_size=640).to(device).eval()
  self.text=np.load(source/'prompt_free.npy').astype(np.float32)
  self.vocab=list(prompt_free_name)
  self.source_hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in source.iterdir() if f.is_file()}
 def predict(self,im):
  w,h=im.size
  lb,_,_=letterbox(np.asarray(im).copy(),(640,640))
  inp=np.ascontiguousarray((lb/255.).transpose(2,0,1)[None].astype(np.float32))
  with torch.inference_mode():
   scores,boxes,embeds=[x[0].cpu().numpy() for x in self.model(torch.from_numpy(inp).to(self.device))]
  keep,_=proposal_nms(scores,boxes,.1,.7,100)
  out=[]
  for k in keep.tolist():
   prob=np_sigmoid((self.text @ embeds[k])*self.scales[k]+self.biases[k])
   cls=int(np.argmax(prob));score=float(prob[cls])
   if score<.4:continue
   box=rescale((640,640),boxes[k].copy(),(h,w)).round().tolist()
   if box[2]<=box[0] or box[3]<=box[1]:raise ValueError('Degenerate official box')
   out.append(dict(id=len(out)+1,label=self.vocab[cls],class_id=cls,box_xyxy=box,score=score))
  return out
