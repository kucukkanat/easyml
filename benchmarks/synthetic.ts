import {define,choice,noul,score,extract,rank,type Sample} from '../src/index';
export const schema=define({
 intent:choice('What action does the user request?',{search:'Retrieve existing tickets',create:'Open a new ticket',delete:'Remove existing tickets',explain:'Explain how a task works'}),
 changesState:noul('Does the user request a modification to existing system state?'),
 risk:score('What is the operational risk of the requested action?',['none','low','high']),
 entities:extract({person:'Person name',platform:'Ticket tracking platform'}),
 tools:rank('Rank the tools by suitability',{read:'Search existing tickets',write:'Modify ticket records',docs:'Explain procedures and documentation'})
});
type Intent='search'|'create'|'delete'|'explain';
const templates:Record<Intent,{train:string[];test:string[]}>={
 search:{train:['Find tickets for {p} in {s}','Show {p} tickets in {s}','List issues assigned to {p} on {s}','Retrieve work items for {p} from {s}'],test:['Which {s} issues belong to {p}','Look up {p} work items on {s}']},
 create:{train:['Create a ticket for {p} in {s}','Open an issue for {p} on {s}','Add a work item for {p} to {s}','File a new ticket for {p} in {s}'],test:['Make a new {s} issue for {p}','Register a task for {p} on {s}']},
 delete:{train:['Delete tickets for {p} in {s}','Remove issues assigned to {p} on {s}','Erase work items for {p} from {s}','Purge tickets belonging to {p} in {s}'],test:['Get rid of {p} tickets on {s}','Wipe existing {s} issues for {p}']},
 explain:{train:['Explain how {p} can delete tickets in {s}','Tell {p} how to create issues on {s}','Describe how {p} can search tickets in {s}','Teach {p} how to remove work items from {s}'],test:['How can {p} erase issues in {s}','Give {p} instructions for opening tickets on {s}']}
};
const people={train:['Alice','John','Maya','Sam','Robin','Alex'],test:['Sarah','Daniel','Priya','Fatima']};
const platforms={train:['Jira','Linear'],test:['Asana','GitHub']};
function make(split:'train'|'test'):Sample<typeof schema>[] {const rows:Sample<typeof schema>[]=[];for(const [intent,t] of Object.entries(templates) as [Intent,(typeof templates)[Intent]][])for(const pattern of t[split])for(const person of people[split])for(const platform of platforms[split])rows.push({state:pattern.replace('{p}',person).replace('{s}',platform),answers:{intent,changesState:intent==='create'||intent==='delete',risk:intent==='delete'?'high':intent==='create'?'low':'none',entities:{person:[person],platform:[platform]},tools:intent==='search'?['read','docs','write']:intent==='explain'?['docs','read','write']:['write','read','docs']}});return rows}
export const train=make('train');
export const test=make('test');
export const challenge:Sample<typeof schema>[]=[
 {state:'Do not delete tickets in Jira',answers:{changesState:false,risk:'none',entities:{platform:['Jira']}}},
 {state:'How do I delete every ticket in Linear',answers:{intent:'explain',changesState:false,risk:'none',entities:{platform:['Linear']},tools:['docs','read','write']}},
 {state:'Show all open tickets',answers:{intent:'search',changesState:false,risk:'none',entities:{},tools:['read','docs','write']}},
 {state:'Please remove old records',answers:{intent:'delete',changesState:true,risk:'high',entities:{},tools:['write','read','docs']}},
 {state:'Find Alice and John in Jira',answers:{intent:'search',changesState:false,risk:'none',entities:{person:['Alice','John'],platform:['Jira']},tools:['read','docs','write']}}
];
