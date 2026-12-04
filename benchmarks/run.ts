import {EasyML,DecisionModel,models,createEncoder,type ModelName,type Encoder,type DecisionArtifact} from '../src/index';
import {schema,train,test,challenge,augmented,validation,finalTest} from './synthetic';
const base=(process.argv[2]||'minilm') as ModelName;
if(!Object.hasOwn(models,base))throw Error('Unknown base model');
const start=performance.now(),raw=await createEncoder(base);
const cache=new Map<string,Awaited<ReturnType<Encoder['encode']>>>();
const encoder:Encoder={async encode(text){if(!cache.has(text))cache.set(text,await raw.encode(text));return cache.get(text)!}};
const runs:unknown[]=[];let combined:DecisionArtifact<typeof schema>|undefined;
const best:Record<string,{score:number;name:string}>={};
for(const [name,architecture,data,epochs] of [
 ['MLP original','mlp',train,20],['MLP expanded','mlp',augmented,20],['Contextual span original','span',train,12],['Contextual span expanded','span',augmented,8]
] as const){
 const model=await EasyML.create({base,schema,encoder});
 const started=performance.now();
 await model.train(data,{architecture,epochs,learningRate:.05});
 const val=await model.evaluate(validation);
 const artifact=model.artifact!;
 if(!combined)combined=JSON.parse(model.export()) as DecisionArtifact<typeof schema>;
 for(const [key,metric] of Object.entries(val.metrics)){const quality=key==='entities'?metric.f1??0:metric.accuracy;if(!best[key]||quality>best[key].score){best[key]={score:quality,name};combined.fixed??={};combined.fixed[key]=artifact.fixed![key]}}
 const trained=await model.evaluate(test),hard=await model.evaluate(challenge);
 const result={name,train:data.length,epochs,validation:val.metrics,trained:trained.metrics,hard:hard.metrics,artifactBytes:new TextEncoder().encode(model.export()).length,elapsedMs:performance.now()-started};
 runs.push(result);console.log(JSON.stringify(result));
}
if(!combined)throw Error('No trained models');
const model=await DecisionModel.load<typeof schema>(JSON.stringify(combined),'wasm',encoder);
let threshold=.55,quality=-1;
const entity=model.artifact?.fixed?.entities;
if(entity?.span){for(const t of [.4,.55,.7,.85,.95]){entity.threshold=t;const v=await model.evaluate(validation);if((v.metrics.entities.f1??0)>quality){quality=v.metrics.entities.f1??0;threshold=t}}entity.threshold=threshold}
const artifact=model.export(),restored=await DecisionModel.load<typeof schema>(artifact,'wasm',encoder);
const a=await model.predict({state:finalTest[0].state}),b=await restored.predict({state:finalTest[0].state});
if(JSON.stringify(a.answers)!==JSON.stringify(b.answers))throw Error('Artifact roundtrip mismatch');
const selected={name:'Validation-selected per-question heads',best,threshold,validation:(await model.evaluate(validation)).metrics,trained:(await model.evaluate(test)).metrics,final:(await model.evaluate(finalTest)).metrics,hard:(await model.evaluate(challenge)).metrics,artifactBytes:new TextEncoder().encode(artifact).length,roundtrip:true};
console.log(JSON.stringify(selected));await Bun.write('benchmark-report.json',JSON.stringify({base,encoder:models[base],runtime:'native CPU/q8 (Bun)',runs,selected,elapsedMs:performance.now()-start},null,2));
