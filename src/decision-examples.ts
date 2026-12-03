import {define,choice,noul,score,extract,type Schema,type Sample} from './decision';
const presets=[
 {id:'agents',name:'Agent routing',entity:'person',description:'A person name',values:['Alice','John','Maya','Sam','Robin','Alex'],actions:[['Find tickets for ','search','none',false],['Create a ticket for ','create','low',false],['Delete tickets for ','delete','high',true],['Explain ticket rules to ','explain','none',false]]},
 {id:'shop',name:'Shopping assistant',entity:'product',description:'A product name',values:['watch','laptop','camera','phone','tablet','headphones'],actions:[['Find a ','discover','none',false],['Compare prices for ','compare','none',false],['Buy a ','buy','high',true],['Return my ','return','medium',true]]},
 {id:'home',name:'Smart home',entity:'device',description:'A household device',values:['lamp','heater','fan','oven','radio','humidifier'],actions:[['Switch on the ','on','low',true],['Switch off the ','off','low',true],['Check the status of the ','status','none',false],['Schedule the ','schedule','medium',true]]}
] as const;
export const decisionExamples=presets.map(p=>{
 const schema:Schema=define({intent:choice('What action is requested?',Object.fromEntries(p.actions.map(a=>[a[1],a[0].trim()]))),changesState:noul('Does the user request a change?'),risk:score('What is the operational risk?',['none','low','medium','high']),entities:extract({[p.entity]:p.description})});
 const data:Sample<Schema>[]=p.values.flatMap(value=>p.actions.map(([prefix,intent,risk,changesState])=>({state:prefix+value,answers:{intent,risk,changesState,entities:{[p.entity]:[value]}}})));
 return {id:p.id,name:p.name,schema,data,prompt:p.actions[0][0]+p.values[0]}
});
