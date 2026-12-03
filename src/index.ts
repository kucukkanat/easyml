import {DecisionModel} from './decision';
export * from './decision';
import { AutoTokenizer, AutoModel } from '@huggingface/transformers';
export const models = {
 'bert-tiny':'onnx-community/bert-tiny-ONNX', 'bert-mini':'onnx-community/bert-mini-ONNX', 'minilm':'Xenova/all-MiniLM-L6-v2', 'bert-small':'onnx-community/bert-small-ONNX', 'distilbert':'Xenova/distilbert-base-uncased'
} as const;
export type ModelName=keyof typeof models;
export type Entity={type:string;start:number;end:number};
export type Example={text:string;intent:string;entities:Entity[]};
export type Vector=number[];
export type Encoder={encode(text:string):Promise<{vector:Vector;tokens:{start:number;end:number;vector:Vector}[]}>};
export const dot=(a:Vector,b:Vector)=>a.reduce((s,x,i)=>s+x*b[i],0);
export const unit=(a:Vector)=>{const n=Math.sqrt(dot(a,a))||1;return a.map(x=>x/n)};
export function mean(v:Vector[]):Vector{return unit(v[0].map((_,i)=>v.reduce((s,x)=>s+x[i],0)/v.length))}
export function validate(data:Example[]){if(!Array.isArray(data)||!data.length)throw Error('Provide a nonempty array');for(const e of data){if(typeof e.text!=='string'||!e.text.trim()||typeof e.intent!=='string'||!e.intent.trim()||!Array.isArray(e.entities))throw Error('Invalid example');let end=0;for(const x of [...e.entities].sort((a,b)=>a.start-b.start)){if(!x.type||!Number.isInteger(x.start)||!Number.isInteger(x.end)||x.start<end||x.end<=x.start||x.end>e.text.length)throw Error('Invalid or overlapping entity span');end=x.end}}}
// Word offsets are reconstructed by independently tokenizing words, and verified against full input IDs.
export async function createEncoder(name:ModelName,device:'wasm'|'webgpu'='wasm',override?:string):Promise<Encoder>{
 const id=override||models[name]; const tokenizer=await AutoTokenizer.from_pretrained(id);const model=await AutoModel.from_pretrained(id,{device,dtype:device==='wasm'?'q8':'fp32'});
 return {async encode(text){const input=tokenizer(text,{truncation:true,max_length:256});const result=await model(input);const tensor=result.last_hidden_state;if(!tensor)throw Error('Encoder must expose last_hidden_state');const dims=tensor.dims;const d=dims[2];const ids=Array.from(input.input_ids.data as ArrayLike<bigint|number>,Number);const hidden=Array.from(tensor.data as ArrayLike<number>);const vec=(i:number)=>unit(hidden.slice(i*d,(i+1)*d));const tokens=[];let cursor=1;for(const match of text.matchAll(/\S+/gu)){const word=match[0];const part=tokenizer(word,{add_special_tokens:false});const sub=Array.from(part.input_ids.data as ArrayLike<bigint|number>,Number);if(cursor+sub.length>=ids.length)break;if(sub.some((x,i)=>ids[cursor+i]!==x))throw Error('Tokenizer alignment failed; use a compatible WordPiece encoder');if(sub.length)tokens.push({start:match.index!,end:match.index!+word.length,vector:mean(sub.map((_,i)=>vec(cursor+i)))});cursor+=sub.length}if(!tokens.length)throw Error('No usable tokens');return {vector:mean(tokens.map(t=>t.vector)),tokens}}};
}
export type Head={labels:string[];weights:Vector[];bias:Vector};
export function scores(h:Head,x:Vector){const z=h.weights.map((w,i)=>dot(w,x)+h.bias[i]);const max=Math.max(...z);const e=z.map(v=>Math.exp(v-max));const s=e.reduce((a,b)=>a+b,0);return e.map(v=>v/s)}
export function fit(rows:{x:Vector;y:string}[],epochs=20,lr=.2,onEpoch?:(epoch:number,loss:number)=>void):Head{if(!rows.length)throw Error('Empty training rows');const labels=[...new Set(rows.map(r=>r.y))];const h={labels,weights:labels.map(()=>rows[0].x.map(()=>0)),bias:labels.map(()=>0)};for(let epoch=0;epoch<epochs;epoch++){let loss=0;for(const r of rows){const p=scores(h,r.x),y=labels.indexOf(r.y);loss-=Math.log(Math.max(p[y],1e-12));for(let j=0;j<labels.length;j++){const g=p[j]-(j===y?1:0);h.bias[j]-=lr*g;for(let k=0;k<r.x.length;k++)h.weights[j][k]-=lr*g*r.x[k]}}onEpoch?.(epoch+1,loss/rows.length)}return h}
function best(h:Head,x:Vector){const p=scores(h,x);const i=p.indexOf(Math.max(...p));return {label:h.labels[i],score:p[i]}}
export type Artifact={version:1;model:ModelName;intent:Head;entity:Head};
export class EasyML{
 static create=DecisionModel.create;
 static loadDecision=DecisionModel.load;
constructor(public encoder:Encoder,public model:ModelName,public artifact?:Artifact){}
 async train(data:Example[],opts:{epochs?:number;learningRate?:number;progress?:(message:string)=>void}={}){validate(data);const intents: {x:Vector;y:string}[]=[],entities: {x:Vector;y:string}[]=[];for(const [i,e] of data.entries()){const f=await this.encoder.encode(e.text);intents.push({x:f.vector,y:e.intent});for(const t of f.tokens){const a=e.entities.find(a=>t.start>=a.start&&t.end<=a.end);entities.push({x:t.vector,y:a?(t.start===a.start?'B:':'I:')+a.type:'O'})}opts.progress?.(`Encoded ${i+1}/${data.length}`)}const fitHead=(r:typeof intents,n:string)=>fit(r,opts.epochs,opts.learningRate,(ep,l)=>opts.progress?.(`${n} epoch ${ep}: loss ${l.toFixed(4)}`));return this.artifact={version:1,model:this.model,intent:fitHead(intents,'Intent'),entity:fitHead(entities,'Entity')}}
 async parse(text:string){if(!this.artifact)throw Error('Train or import a model first');const f=await this.encoder.encode(text);const intent=best(this.artifact.intent,f.vector);const entities:(Entity&{text:string;score:number})[]=[];let active=false;for(const t of f.tokens){const p=best(this.artifact.entity,t.vector);if(p.label==='O'){active=false;continue}const type=p.label.slice(2);const last=entities.at(-1);if(active&&p.label.startsWith('I:')&&last?.type===type){last.end=t.end;last.text=text.slice(last.start,last.end);last.score=Math.min(last.score,p.score)}else entities.push({type,start:t.start,end:t.end,text:text.slice(t.start,t.end),score:p.score});active=true}return {intent,entities}}
 async classify(text:string,schema:Record<string,string>){const q=(await this.encoder.encode(text)).vector;return Promise.all(Object.entries(schema).map(async ([label,description])=>({label,score:dot(q,(await this.encoder.encode(description)).vector)}))).then(x=>x.sort((a,b)=>b.score-a.score))}
 async extract(text:string,schema:Record<string,string>,threshold=.55){const f=await this.encoder.encode(text);const labels=await Promise.all(Object.entries(schema).map(async ([type,description])=>({type,v:(await this.encoder.encode(description)).vector})));const spans=[];for(let i=0;i<f.tokens.length;i++)for(let j=i;j<Math.min(i+5,f.tokens.length);j++){const v=mean(f.tokens.slice(i,j+1).map(t=>t.vector));for(const l of labels){const score=dot(v,l.v);if(score>=threshold)spans.push({type:l.type,start:f.tokens[i].start,end:f.tokens[j].end,score,text:text.slice(f.tokens[i].start,f.tokens[j].end)})}}return spans.sort((a,b)=>b.score-a.score).filter((x,i,a)=>!a.slice(0,i).some(y=>y.start<x.end&&x.start<y.end))}
 export(){if(!this.artifact)throw Error('No trained model');return JSON.stringify(this.artifact)}
 static async load(json:string,device:'wasm'|'webgpu'='wasm'){const a=JSON.parse(json) as Artifact;if(a.version!==1||!Object.hasOwn(models,a.model))throw Error('Unsupported artifact');return new EasyML(await createEncoder(a.model,device),a.model,a)}
}
