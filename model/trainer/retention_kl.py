"""Frozen old-model KL on replayed assistant targets, never on new tool decisions."""
import math
import torch
import torch.nn.functional as F

def token_kl_sum(student_rows,reference_rows,temperature=1.0):
    if student_rows.ndim!=2 or student_rows.shape!=reference_rows.shape:
        raise ValueError('KL inputs must be aligned [target_tokens, vocabulary] matrices')
    if not math.isfinite(temperature) or temperature<=0:raise ValueError('temperature must be positive')
    student=F.log_softmax(student_rows.float()/temperature,dim=-1)
    reference=F.log_softmax(reference_rows.detach().float()/temperature,dim=-1)
    return F.kl_div(student,reference,reduction='sum',log_target=True)*(temperature**2)

class FrozenReplayKL:
    def __init__(self,reference_model,weight=1.0,temperature=1.0,logger=None):
        if not math.isfinite(weight) or weight<0:raise ValueError('KL weight must be nonnegative')
        if not math.isfinite(temperature) or temperature<=0:raise ValueError('temperature must be positive')
        self.reference=reference_model.eval();self.reference.requires_grad_(False)
        self.weight=weight;self.temperature=temperature;self.logger=logger;self.calls=0
        self.last={}

    def __call__(self,logits,labels,input_ids,attention_mask,batch):
        if 'retention_reference' not in batch:raise ValueError('Missing per-record retention_reference mask')
        flags=batch['retention_reference'].to(device=logits.device,dtype=torch.bool)
        if flags.shape!=(input_ids.shape[0],):raise ValueError('Retention row mask must have shape [batch]')
        if not flags.any():
            self.last={'reference_rows':0,'reference_tokens':0,'kl_sum':0.0}
            return logits.new_zeros(())
        indices=flags.nonzero(as_tuple=True)[0]
        old_attention=attention_mask[indices]
        length=int(old_attention.sum(dim=1).max().item())
        if not torch.equal(old_attention,torch.arange(old_attention.shape[1],device=logits.device)[None,:]<old_attention.sum(dim=1)[:,None]):
            raise ValueError('Retention replay requires right-padded attention masks')
        old_labels=labels[indices,:length]
        local_rows,positions=(old_labels[:,1:]!=-100).nonzero(as_tuple=True)
        if not len(positions):raise ValueError('Old replay rows have no assistant targets')
        self.reference.eval()
        with torch.no_grad():
            output=self.reference(input_ids=input_ids[indices,:length],attention_mask=old_attention[:,:length],
                                  use_cache=False,return_dict=True)
            reference_rows=output.logits[local_rows,positions,:]
        del output
        # Position t predicts label t+1. Gather only supervised logits, not prompt/tool positions.
        student_rows=logits[indices[local_rows],positions,:]
        kl=token_kl_sum(student_rows,reference_rows,self.temperature)
        total_targets=int((labels[:,1:]!=-100).sum().item())
        self.calls+=1
        self.last={'reference_rows':len(indices),'reference_tokens':len(positions),'all_target_tokens':total_targets,
                   'kl_sum':kl.detach().item(),'kl_per_old_token':kl.detach().item()/len(positions),'reference_calls':self.calls}
        if self.logger:self.logger(dict(self.last))
        # The caller weights micro-batches by all target tokens; this preserves exact accumulation.
        return self.weight*kl/total_targets
