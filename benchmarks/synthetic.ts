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

 // Additional independent phrasing families. The original held-out set remains untouched.
const diverse:Record<Intent,string[]>={
 search:['Could you pull up the issues for {p} in {s}','I need to see what {p} has assigned in {s}','Check whether {p} has open work on {s}','What tickets are assigned to {p} in {s}','Please fetch the work assigned to {p} from {s}','Locate existing records for {p} on {s}','Get me a list of {p} tasks in {s}','Can you browse the backlog for {p} on {s}'],
 create:['Please submit a new request for {p} using {s}','Could you add an issue on {s} for {p}','I need a fresh ticket assigned to {p} in {s}','Start a new work item for {p} using {s}','Log a bug for {p} in {s}','Raise a new issue on {s} for {p}','Put a new task in the backlog for {p} in {s}','Set up a ticket assigned to {p} using {s}'],
 delete:['Please discard the old issues for {p} in {s}','Can you clear the backlog assigned to {p} on {s}','Remove all existing records for {p} using {s}','I want the tickets belonging to {p} gone from {s}','Drop the existing tasks for {p} from {s}','Destroy the obsolete work items for {p} in {s}','Clean out the tickets assigned to {p} on {s}','Please eliminate all issues for {p} in {s}'],
 explain:['What is the procedure for deleting tickets for {p} on {s}','Could you explain to {p} the process of adding an issue in {s}','I want instructions about finding tasks for {p} in {s}','Describe the steps to remove records for {p} on {s}','Show {p} how issue creation works in {s}','Explain the meaning of deleting a task for {p} in {s}','Do not actually create anything just explain the process to {p} on {s}','Give an overview of how to manage issues for {p} using {s}']
};
export const augmented:Sample<typeof schema>[]=[...train];
for(const [intent,patterns] of Object.entries(diverse) as [Intent,string[]][])for(const pattern of patterns)for(const person of ['Emma','Noah','Olivia','Liam','Ava','Lucas','Sofia','Omar'])for(const platform of ['Trello','YouTrack','Monday','ClickUp'])augmented.push({state:pattern.replace('{p}',person).replace('{s}',platform),answers:{intent,changesState:intent==='create'||intent==='delete',risk:intent==='delete'?'high':intent==='create'?'low':'none',entities:{person:[person],platform:[platform]},tools:intent==='search'?['read','docs','write']:intent==='explain'?['docs','read','write']:['write','read','docs']}});

 // Validation and final test use different templates and vocabulary from training and the original comparison set.
const fresh:Record<Intent,[string,string,string,string]>={
 search:['Bring up the queue of {p} inside {s}','I would like to inspect {p} tasks using {s}','Can I see the outstanding jobs for {p} in {s}','Display existing assignments for {p} from {s}'],
 create:['Submit an assignment for {p} through {s}','Please initiate a task for {p} inside {s}','Enter a fresh work request for {p} into {s}','Put another issue under {p} in {s}'],
 delete:['Clear away the records assigned to {p} inside {s}','Please discard the backlog entries of {p} through {s}','Take the existing issues for {p} out of {s}','Eliminate the assignments belonging to {p} from {s}'],
 explain:['Walk {p} through the steps for removing an issue inside {s}','Provide guidance to {p} about submitting requests through {s}','What should {p} know about clearing tasks in {s}','Describe the workflow for assigning tickets to {p} inside {s}']
};
function freshSplit(final:boolean):Sample<typeof schema>[] {const rows:Sample<typeof schema>[]=[];for(const [intent,patterns] of Object.entries(fresh) as [Intent,string[]][])for(const pattern of patterns.slice(final?2:0,final?4:2))for(const person of final?['Nina','Hassan','Grace','Mateo']:['Eva','Ben','Iris','Yusuf'])for(const platform of final?['Basecamp','Redmine']:['Shortcut','Wrike'])rows.push({state:pattern.replace('{p}',person).replace('{s}',platform),answers:{intent,changesState:intent==='create'||intent==='delete',risk:intent==='delete'?'high':intent==='create'?'low':'none',entities:{person:[person],platform:[platform]},tools:intent==='search'?['read','docs','write']:intent==='explain'?['docs','read','write']:['write','read','docs']}});return rows}
export const validation=freshSplit(false);
export const finalTest=freshSplit(true);

 // Keep the original comparison sets immutable. Add multiword entities, negative commands,
 // and missing entities; these are separate linguistic constructions, not just substitutions.
export const bioTraining:Sample<typeof schema>[]=[...train,...augmented.slice(train.length).filter((_,i)=>(Math.floor(i/4)+i%4)%4===0)];
for(const [p,s] of [['Maria Chen','Azure DevOps'],['David Park','Zoho Projects'],['Elena Rossi','Team Work'],['Ahmed Khan','Open Project']]){
 const add=(state:string,intent:Intent,entities:{person?:string[];platform?:string[]})=>bioTraining.push({state,answers:{intent,changesState:intent==='create'||intent==='delete',risk:intent==='delete'?'high':intent==='create'?'low':'none',entities,tools:intent==='search'?['read','docs','write']:intent==='explain'?['docs','read','write']:['write','read','docs']}});
 add('Check the backlog of '+p+' using '+s,'search',{person:[p],platform:[s]});
 add('On '+s+' please assign a fresh issue to '+p,'create',{person:[p],platform:[s]});
 add('Discard the stale entries belonging to '+p+' through '+s,'delete',{person:[p],platform:[s]});
 add('Do not remove anything just show '+p+' how deletion works on '+s,'explain',{person:[p],platform:[s]});
 add('Tell me how to clear work items in '+s,'explain',{platform:[s]});
 add('Find outstanding work for '+p,'search',{person:[p]});
 bioTraining.push({state:'Never erase the tickets on '+s,answers:{changesState:false,risk:'none',entities:{platform:[s]}}});
}
bioTraining.push(
 {state:'Show me the backlog',answers:{intent:'search',changesState:false,risk:'none',entities:{},tools:['read','docs','write']}},
 {state:'Do not execute the change',answers:{changesState:false,risk:'none',entities:{}}},
 {state:'What would happen if I removed all issues',answers:{intent:'explain',changesState:false,risk:'none',entities:{},tools:['docs','read','write']}},
 {state:'Search records for Maria Chen and David Park',answers:{intent:'search',changesState:false,risk:'none',entities:{person:['Maria Chen','David Park']},tools:['read','docs','write']}}
);
export const stress:Sample<typeof schema>[]=[
 {state:'Locate issues for Julia Novak in Oracle Projects',answers:{intent:'search',changesState:false,risk:'none',entities:{person:['Julia Novak'],platform:['Oracle Projects']},tools:['read','docs','write']}},
 {state:'Put a fresh task under Miguel Santos on Rally Software',answers:{intent:'create',changesState:true,risk:'low',entities:{person:['Miguel Santos'],platform:['Rally Software']},tools:['write','read','docs']}},
 {state:'Erase work assigned to Amira Saleh from Oracle Projects',answers:{intent:'delete',changesState:true,risk:'high',entities:{person:['Amira Saleh'],platform:['Oracle Projects']},tools:['write','read','docs']}},
 {state:'How would I erase work for Julia Novak in Rally Software',answers:{intent:'explain',changesState:false,risk:'none',entities:{person:['Julia Novak'],platform:['Rally Software']},tools:['docs','read','write']}},
 {state:'Please refrain from erasing records in Oracle Projects',answers:{changesState:false,risk:'none',entities:{platform:['Oracle Projects']}}},
 {state:'Get tasks for Julia Novak and Amira Saleh',answers:{intent:'search',changesState:false,risk:'none',entities:{person:['Julia Novak','Amira Saleh']},tools:['read','docs','write']}},
 {state:'I need to inspect the backlog',answers:{intent:'search',changesState:false,risk:'none',entities:{},tools:['read','docs','write']}},
 {state:'Explain how to remove a work item',answers:{intent:'explain',changesState:false,risk:'none',entities:{},tools:['docs','read','write']}}
];
