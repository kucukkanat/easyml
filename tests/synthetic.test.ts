import {test,expect} from 'bun:test';
import {train,test as heldout,challenge,schema} from '../benchmarks/synthetic';
import {validateSchema} from '../src/index';
test('synthetic split has disjoint prompts and entities',()=>{validateSchema(schema);expect(train.length).toBe(192);expect(heldout.length).toBe(64);const seen=new Set(train.map(s=>s.state));const people=new Set(train.flatMap(s=>s.answers.entities?.person??[]));const platforms=new Set(train.flatMap(s=>s.answers.entities?.platform??[]));for(const s of heldout){expect(seen.has(s.state)).toBe(false);for(const p of s.answers.entities?.person??[])expect(people.has(p)).toBe(false);for(const p of s.answers.entities?.platform??[])expect(platforms.has(p)).toBe(false)}expect(challenge.length).toBe(5)});
test('all generated entity annotations match the text',()=>{for(const s of [...train,...heldout,...challenge])for(const values of Object.values(s.answers.entities??{}))for(const value of values??[])expect(String(s.state).split(/\s+/).includes(value)).toBe(true)});

import {bioTraining,validation,finalTest,stress} from '../benchmarks/synthetic';
test('new benchmark splits have no duplicate prompts',()=>{const seen=new Set(bioTraining.map(s=>s.state));expect(bioTraining.length).toBe(480);for(const split of [heldout,validation,finalTest,stress])for(const s of split){expect(seen.has(s.state)).toBe(false);seen.add(s.state)}});
test('multiword annotations are exact substrings',()=>{for(const s of [...bioTraining,...stress])for(const values of Object.values(s.answers.entities??{}))for(const value of values??[])expect(String(s.state).includes(value)).toBe(true)});
