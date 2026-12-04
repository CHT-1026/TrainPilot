"""One shared execution loop for teacher collection and native student evaluation."""
import json
import time

from .environment import Environment, SYSTEM, TOOLS, canonical
from .scoring import validate

def run(task, complete, *, max_rounds=10, max_calls=12, seed_calls=()):
    env = Environment(task)
    messages = [{'role':'system','content':SYSTEM}, {'role':'user','content':task['question']}]
    for index,call in enumerate(seed_calls):
        result=env.run(call['name'],call['arguments'])
        if canonical(result)!=canonical(call['result']):
            raise ValueError('Seed observation differs from actual environment execution')
        id=f'seed_{index}'
        messages.append({'role':'assistant','content':'','reasoning_content':'','tool_calls':[{'id':id,'type':'function',
                         'function':{'name':call['name'],'arguments':canonical(call['arguments'])}}]})
        messages.append({'role':'tool','tool_call_id':id,'content':canonical(result)})
    teacher_start=len(messages)
    turns, final, status = [], None, 'round_budget_exhausted'
    started = time.monotonic()
    for _ in range(max_rounds):
        try:
            reply = complete(messages, TOOLS)
        except Exception as error:
            status = type(error).__name__
            break
        turn = {k:v for k,v in reply.items() if k != 'message'}
        message = reply['message']
        turns.append(turn)
        if reply.get('protocol_error'):
            status=reply['protocol_error'];break
        if reply.get('stop_reason') in {'length','max_new_tokens'}:
            status = 'output_truncated';break
        selected = message.get('tool_calls') or []
        if selected:
            if len(env.calls)+len(selected) > max_calls:
                status = 'tool_budget_exhausted';break
            cleaned = []
            try:
                for call in selected:
                    function = call['function']; arguments = function['arguments']
                    if isinstance(arguments,str): arguments=json.loads(arguments)
                    if not isinstance(arguments,dict): raise ValueError('arguments_must_be_object')
                    cleaned.append({'id':call['id'],'type':'function','function':
                                    {'name':function['name'],'arguments':canonical(arguments)}})
            except (KeyError,TypeError,ValueError):
                status = 'invalid_native_tool_call';break
            # The teacher's hidden reasoning and pre-call narration are not student labels.
            assistant={'role':'assistant','content':'','tool_calls':cleaned}
            if message.get('reasoning_content'):
                assistant['reasoning_content']=message['reasoning_content']
            messages.append(assistant)
            for call in cleaned:
                function=call['function']
                result=env.run(function['name'],json.loads(function['arguments']))
                messages.append({'role':'tool','tool_call_id':call['id'],'content':canonical(result)})
            continue
        content = message.get('content') or ''
        messages.append({'role':'assistant','content':content})
        try:
            final = json.loads(content)
        except (TypeError,ValueError):
            status = 'invalid_final_json'
        else:
            status = 'finished'
        break
    check = validate(task,final,env) if final is not None else {'passed':False,'errors':[status]}
    return {'id':task['id'],'split':task['split'],'family':task['family'],
            'passed':status=='finished' and check['passed'],'status':status,'validation':check,
            'messages':[{k:v for k,v in m.items() if k!='reasoning_content'} for m in messages],
            'calls':env.calls,'turns':turns,
            'seed_call_count':len(seed_calls),'teacher_start_message_index':teacher_start,
            'rounds':len(turns),'seconds':round(time.monotonic()-started,3)}
