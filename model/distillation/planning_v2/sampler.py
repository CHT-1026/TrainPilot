"""API teacher and local greedy student expose identical completion records and budgets."""
import hashlib,json,time
from contextlib import contextmanager
from pathlib import Path
import httpx
from agent.app.core.config import thinking_extra_body,completion_token_budget
from agent.app.planning.planner import PlannerFailure

class APISampler:
 def __init__(self,profile,max_calls=16,max_tokens=24000):
  self.profile=profile;self.max_calls=max_calls;self.max_tokens=max_tokens;self.reset()
 def reset(self):self.calls=0;self.tokens=0;self.records=[];self.seconds=0
 @property
 def identity(self):return {'mode':'api','model':self.profile['OPENAI_MODEL'],
  'endpoint_sha256':hashlib.sha256(self.profile['OPENAI_API_BASE'].rstrip('/').encode()).hexdigest()}
 def request(self,messages,tools,max_new,timeout):
  if self.calls>=self.max_calls or self.tokens>=self.max_tokens:raise PlannerFailure('GLOBAL_MODEL_BUDGET',retryable=False)
  self.calls+=1;started=time.monotonic()
  body={'model':self.profile['OPENAI_MODEL'],'messages':messages,'temperature':0,
        'max_tokens':completion_token_budget(self.profile['OPENAI_MODEL'],max_new)}
  if tools:body.update(tools=tools,tool_choice='auto')
  body.update(thinking_extra_body(self.profile['OPENAI_MODEL'],value=self.profile.get('OPENAI_ENABLE_THINKING','')) or {})
  try:
   with httpx.Client(trust_env=False,timeout=min(timeout,120)) as client:
    response=client.post(self.profile['OPENAI_API_BASE'].rstrip('/')+'/chat/completions',json=body,
        headers={'Authorization':'Bearer '+self.profile['OPENAI_API_KEY']});response.raise_for_status();result=response.json()
  except httpx.HTTPError as exc:raise PlannerFailure('TEACHER_TRANSPORT_'+type(exc).__name__) from None
  finally:self.seconds+=time.monotonic()-started
  used=result.get('usage',{}).get('total_tokens',0);self.tokens+=used
  message=result['choices'][0]['message'];clean={k:v for k,v in message.items() if k in {'role','content','tool_calls'}}
  result['choices'][0]['message']=clean
  self.records.append({'messages':messages,'tools':tools,'response':result,'reported_tokens':used})
  return result

class StudentSampler:
 def __init__(self,base,adapter,max_calls=16,max_tokens=24000,goal_adapter=None,business_adapter=None):
  import torch
  from transformers import AutoTokenizer,AutoModelForCausalLM
  from peft import PeftModel
  torch.set_num_threads(4)
  self.tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True)
  lm=AutoModelForCausalLM.from_pretrained(base,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda')
  self.lm=PeftModel.from_pretrained(lm,adapter).eval()
  self.adapter_sha256=hashlib.sha256((Path(adapter)/'adapter_model.safetensors').read_bytes()).hexdigest()
  self.goal_adapter_sha256=None;self.active_adapter='default'
  self.business_adapter_sha256=None
  if business_adapter:
   business_tokenizer=AutoTokenizer.from_pretrained(business_adapter,local_files_only=True)
   if self.tokenizer.get_vocab()!=business_tokenizer.get_vocab() or self.tokenizer.chat_template!=business_tokenizer.chat_template:raise ValueError('business_tokenizer_mismatch')
   self.lm.load_adapter(business_adapter,adapter_name='business');self.lm.eval();self.lm.set_adapter('default')
   self.business_adapter_sha256=hashlib.sha256((Path(business_adapter)/'adapter_model.safetensors').read_bytes()).hexdigest()
  if goal_adapter:
   goal_tokenizer=AutoTokenizer.from_pretrained(goal_adapter,local_files_only=True)
   if self.tokenizer.get_vocab()!=goal_tokenizer.get_vocab() or self.tokenizer.chat_template!=goal_tokenizer.chat_template:raise ValueError('goal_tokenizer_mismatch')
   self.lm.load_adapter(goal_adapter,adapter_name='goal');self.lm.eval();self.lm.set_adapter('default')
   self.goal_adapter_sha256=hashlib.sha256((Path(goal_adapter)/'adapter_model.safetensors').read_bytes()).hexdigest()
  self.max_calls=max_calls;self.max_tokens=max_tokens;self.reset()
 def reset(self):self.calls=0;self.tokens=0;self.records=[];self.seconds=0
 @property
 def identity(self):return {'mode':'local_student','model':'qwen3-1.7b-joint-planning','adapter_sha256':self.adapter_sha256,
  'decode':'greedy_bfloat16_base_fp32_adapter','context_limit':4096,
  **({'goal_adapter_sha256':self.goal_adapter_sha256,'routing':'goal-contract-adapter-then-fixed-planning-adapter'} if self.goal_adapter_sha256 else {}),
  **({'business_adapter_sha256':self.business_adapter_sha256,'planning_routing':'goal-kind-frozen-student-adapters'} if self.business_adapter_sha256 else {})}
 @contextmanager
 def business_scope(self):
  if not self.business_adapter_sha256:raise ValueError('business_adapter_not_loaded')
  previous=self.active_adapter;self.active_adapter='business';self.lm.set_adapter('business')
  try:yield
  finally:self.active_adapter=previous;self.lm.set_adapter(previous)
 @contextmanager
 def goal_scope(self):
  if not self.goal_adapter_sha256:raise ValueError('goal_adapter_not_loaded')
  previous=self.active_adapter;self.active_adapter='goal';self.lm.set_adapter('goal')
  try:yield
  finally:self.active_adapter=previous;self.lm.set_adapter(previous)
 def request(self,messages,tools,max_new,timeout):
  import torch
  from model.serving.weights import generate
  from model.serving.token_rows import materialized_token_rows
  from model.serving.tool_protocol import parse_tool_output,template_messages
  if self.calls>=self.max_calls:raise PlannerFailure('GLOBAL_MODEL_BUDGET',retryable=False)
  ids=self.tokenizer.apply_chat_template(template_messages(messages),tools=tools,tokenize=True,add_generation_prompt=True,enable_thinking=False)
  limit=min(max_new,self.max_tokens-self.tokens-len(ids),4096-len(ids))
  if limit<=0:raise PlannerFailure('GLOBAL_TOKEN_BUDGET',retryable=False)
  if len(ids)+limit>4096:raise PlannerFailure('PLANNER_CONTEXT_BUDGET',retryable=False)
  self.calls+=1;started=time.monotonic()
  with torch.inference_mode(),materialized_token_rows(self.lm,self.active_adapter):
   result=generate(self.lm,self.tokenizer,ids,'cuda',limit)
  self.seconds+=time.monotonic()-started;used=len(ids)+result['generated_tokens'];self.tokens+=used
  message={'role':'assistant','content':result['text']};finish='stop' if result['stop_reason']=='eos' else 'length'
  protocol_error=None
  if tools and finish!='length':
   try:message=parse_tool_output(result['text'])
   except (ValueError,TypeError) as exc:protocol_error=type(exc).__name__
  response={'choices':[{'message':message,'finish_reason':finish}],
            'usage':{'total_tokens':used,'prompt_tokens':len(ids),'completion_tokens':result['generated_tokens']}}
  self.records.append({'messages':messages,'tools':tools,'response':response,'reported_tokens':used,
                       'raw_output':result['raw_text'],'protocol_error':protocol_error,'selected_adapter':self.active_adapter})
  return response
