from pathlib import Path
import hashlib,torch
def digest(value):
 h=hashlib.sha256()
 def visit(x):
  if torch.is_tensor(x):
   t=x.detach().cpu().contiguous();h.update(str((str(t.dtype),tuple(t.shape))).encode());h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
  elif isinstance(x,dict):
   for k in sorted(x,key=lambda q:repr(q)):h.update(repr(k).encode());visit(x[k])
  elif isinstance(x,(tuple,list)):
   h.update(str(type(x).__name__).encode())
   for v in x:visit(v)
  else:h.update(repr(x).encode())
 visit(value);return h.hexdigest()

def checkpoint_runtime_state(ckpt):
 ema=[v for k,v in ckpt['callbacks'].items() if 'EMAWeightsCallback' in str(k)]
 assert len(ema)==1 and ckpt.get('optimizer_states') and len(ckpt['optimizer_states'])==1
 # Lightning stores the scaler payload under the native precision-plugin key.
 amp=ckpt.get('MixedPrecision') or None
 opt=ckpt['optimizer_states'][0]
 return dict(global_step=int(ckpt['global_step']),model_hash=digest(ckpt['state_dict']),
  optimizer_hash=digest(opt),scheduler_hash=digest(ckpt['lr_schedulers']),amp_hash=digest(amp),
  ema_hash=digest(ema[0]['ema_state']),ema_updates=int(ema[0]['updates']),
  learning_rates=[float(x['lr']) for x in opt['param_groups']])
def derive(path):
 ckpt=torch.load(path,map_location='cpu',mmap=True,weights_only=False)
 return checkpoint_runtime_state(ckpt)
