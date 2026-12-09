// ViPath exact base top-K; training corpus is separate from evaluation observations.
import fs from 'node:fs';
import {train,decode} from '../upstream/ViPath/lv4s.mjs';
const [trainFile,sourceFile,outFile]=process.argv.slice(2);
if(!outFile)throw Error('usage: node scripts/lattice.mjs train.jsonl source.jsonl candidates.jsonl');
const read=p=>fs.readFileSync(p,'utf8').trim().split(/\r?\n/).filter(Boolean).map(JSON.parse);
const training=read(trainFile);
if(training.some(r=>r.split!=='train'))throw Error('training lexicon must use train split');
const model=train(training.map(r=>r.text));
const fold=s=>s.normalize('NFD').replace(/\p{M}/gu,'').replace(/đ/g,'d').replace(/Đ/g,'D');
const stream=fs.openSync(outFile,'wx');
try{
 for(const r of read(sourceFile)){
  // v0.1 intentionally only letter/space utterances (no punctuation or names policy).
  const gold=r.text.normalize('NFC').trim().toLowerCase().replace(/\s+/g,' ');
  if(!/^\p{L}+(?: \p{L}+)*$/u.test(gold)||gold.split(' ').length>128)continue;
  const input=fold(gold),result=await decode(input,model,{mode:'plain',K:32,segWeight:0});
  const paths=result.paths.map(p=>p.path);
  const gold_index=paths.findIndex(p=>p.join(' ')===gold);
  fs.writeSync(stream,JSON.stringify({id:r.id,split:r.split,observation:input.split(' '),paths,costs:result.paths.map(p=>p.baseCost),gold_index,gold})+'\n');
 }
}finally{fs.closeSync(stream);}
