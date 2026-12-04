import {EasyML,DecisionModel,models,createEncoder,type ModelName,type Encoder} from '../src/index';
import {schema,train,test,challenge,augmented} from './synthetic';
const base=(process.argv[2]||'minilm') as ModelName;
if(!Object.hasOwn(models,base))throw Error('Unknown base model');
const start=performance.now(),raw=await createEncoder(base);
const cache=new Map<string,Awaited<ReturnType<Encoder['encode']>>>();
const encoder:Encoder={async encode(text){if(!cache.has(text))cache.set(text,await raw.encode(text));return cache.get(text)!}};
const runs=[];
for(const [name,architecture,data] of [
 ['shared baseline','shared',train],['task-specific linear','linear',train],['task-specific MLP','mlp',train],['MLP + diversified data','mlp',augmented]
] as const){
 const model=await EasyML.create({base,schema,encoder});
 const started=performance.now();const losses:number[]=[];
 const before=await model.evaluate(test);
 await model.train(data,{architecture,epochs:20,learningRate:.05,onProgress:e=>{if(e.phase==='training')losses.push(e.loss)}});
 const trained=await model.evaluate(test),hard=await model.evaluate(challenge);
 const artifact=model.export(),restored=await DecisionModel.load<typeof schema>(artifact,'wasm',encoder);
 const a=await model.predict({state:test[0].state}),b=await restored.predict({state:test[0].state});
 if(JSON.stringify(a.answers)!==JSON.stringify(b.answers))throw Error('Artifact roundtrip mismatch');
 const result={name,train:data.length,test:test.length,challenge:challenge.length,before:before.metrics,trained:trained.metrics,hard:hard.metrics,artifactBytes:new TextEncoder().encode(artifact).length,elapsedMs:performance.now()-started,roundtrip:true};
 runs.push(result);console.log(JSON.stringify(result));
}
const report={base,encoder:models[base],runtime:'native CPU/q8 (Bun), shared embedding cache',runs,elapsedMs:performance.now()-start};
await Bun.write('benchmark-report.json',JSON.stringify(report,null,2));
