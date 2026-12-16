'use strict';
const $=id=>document.getElementById(id);
const set=(id,text)=>$(id).textContent=text;
const ms=n=>(n/1000).toFixed(2)+'s';
const label={drop:'Prop drops',reaction:'Audible reaction'};
const reject={reverse:'Events are in the opposite order',one_missing:'One required event was not found',gap:'Events overlap or fall outside the window'};
let busy=false,local=false,selected=null,wanted=null;
const player=$('player');
async function json(path,opts){
 const r=await fetch(path,opts);const d=await r.json();if(!r.ok)throw Error(d.error||'Search did not finish.');return d;
}
function timelineJump(t,play=false){
 wanted={t,play};
 jumpIfReady();
}
function jumpIfReady(){
 if(!wanted||player.readyState<1)return;
 const {t,play}=wanted;wanted=null;player.currentTime=Math.max(0,t/1000);
 if(play)player.play().catch(()=>{});
}
player.addEventListener('loadedmetadata',jumpIfReady);
function choose(entry,buttons){
 selected=entry;
 $('viewer').hidden=false;
 player.src='/media/'+encodeURIComponent(entry.name);
 set('clip-title',entry.title);
 set('viewer-mode',entry.reason?'REJECTED LOOKALIKE':'SOURCE FOOTAGE');
 timelineJump(entry.first_start,false);
 buttons.forEach(el=>el.setAttribute('aria-pressed',String(el.dataset.name===entry.name)));
 const box=$('moments');box.replaceChildren();
 for(const role of ['first','second']){
  if(!entry[role+'_kind'])continue;
  const b=document.createElement('button');
  b.textContent=label[entry[role+'_kind']]+' · '+ms(entry[role+'_start']);
  b.title=entry[role+'_source'];
  b.onclick=()=>timelineJump(Math.max(0,entry[role+'_start']-160),true);
  box.append(b);
 }
}
function render(r){
 const result=$('search-results');result.hidden=false;
 const cards=$('matches');cards.replaceChildren();
 $('viewer').hidden=!r.matches.length;
 if(!r.matches.length){player.pause();player.removeAttribute('src');player.load();wanted=null;selected=null;}
 set('result-title',r.matches.length?r.matches.length+' playable match'+(r.matches.length===1?'':'es'):'No verified sequence');
 set('reasoning',r.query.second?label[r.query.first]+' → '+label[r.query.second]+'. Same clip, gap ≤ '+ms(r.query.gap)+'.':'Single-event search: '+label[r.query.first]+'.');
 set('planner',r.planner);
 const buttons=[];
 for(const entry of r.matches){
  const button=document.createElement('button');button.className='card';button.dataset.name=entry.name;
  const title=document.createElement('span'),times=document.createElement('small');
  title.textContent=entry.title;
  times.textContent=ms(entry.first_start)+(entry.second_kind?' → '+ms(entry.second_start):'');
  times.className='timestamp';button.append(title,times);cards.append(button);buttons.push(button);
  button.onclick=()=>choose(entry,buttons);
 }
 if(r.matches.length)choose(r.matches[0],buttons);
 $('rejected').hidden=!r.query.second;
 if(r.query.second){
  set('excluded',r.counts.reverse+' reverse order · '+r.counts.one_missing+' one event missing · '+r.counts.gap+' overlap or gap too long · '+r.counts.neither+' neither event detected.');
  const list=$('decoys');list.replaceChildren();
  for(const d of r.decoys.slice(0,9)){
   const p=document.createElement('button');p.className='decoy';p.textContent=d.title+' · '+reject[d.reason];
   p.onclick=()=>{choose(d,buttons);$('viewer').scrollIntoView({block:'nearest'});};list.append(p);
  }
 }
}
async function run(){
 if(busy)return;
 busy=true;$('search').disabled=true;set('status','Checking the indexed timeline…');
 try{
  const data=await json('/api/search',{method:'POST',headers:{'Content-Type':'application/json'},
     body:JSON.stringify({query:$('query').value,genai:local&&$('genai').checked})});
  render(data);set('status',data.matches.length?'Evidence found. Use the timestamp buttons to play each moment.':'No matching evidence. Try reversing the order or increasing the gap.');
 }catch(e){set('status',e.message);}
 finally{busy=false;$('search').disabled=false;}
}
$('search').onclick=run;
$('query').onkeydown=e=>{if(e.key==='Enter')run();};
document.querySelectorAll('[data-query]').forEach(b=>b.onclick=()=>{if(!busy){$('query').value=b.dataset.query;run();}});
json('/api/status').then(d=>{
 local=!!d.model;$('genai').disabled=!local;
 $('genai').parentElement.title=local?'Local model: '+d.model:'See the README to enable Ollama; queries work without it.';
 set('library',d.clips+' CLIPS · '+Object.values(d.events).reduce((a,b)=>a+b,0)+' DETECTED EVENTS');run();
}).catch(e=>set('status',e.message));
