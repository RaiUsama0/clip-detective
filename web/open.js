'use strict';
const $=id=>document.getElementById(id);
const set=(id,s)=>$(id).textContent=s;
const sec=n=>(n/1000).toFixed(2)+'s';
let selected=null,current=null,query='',thenText='',mode='visual',busy=false,vision=false;
async function api(path,data){
 const r=await fetch(path,data===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
 const body=await r.json();
 if(!r.ok)throw Error(body.error||'This step did not finish.');
 return body;
}
function show(item,second=false){
 selected=item;
 current=second?item.second_ms:item.at_ms;
 set('source-title',item.name);set('time','Sampled source time: '+sec(current)+(item.width?' · '+item.width+' × '+item.height:''));
 $('viewer').hidden=false;
 $('second-frame').hidden=item.second_ms===undefined||second;
 $('video').pause();$('video').removeAttribute('src');$('video').load();$('video').hidden=true;
 $('frame').hidden=false;$('frame').src='/api/open/frame/'+item.id+'/'+current;
 $('verify').disabled=!vision||mode==='speech';
 set('verification','');
}
function render(d){
 $('open-results').hidden=false;$('viewer').hidden=true;
 const list=$('candidates');list.replaceChildren();
 set('result-title',d.results.length?d.results.length+' candidate moments':'No candidate moments');
 for(const item of d.results){
  const b=document.createElement('button');b.className='card';
  const main=document.createElement('span'),detail=document.createElement('small');
  main.textContent=item.name;
  detail.textContent=item.second_ms!==undefined?sec(item.at_ms)+' → '+sec(item.second_ms)
    :sec(item.at_ms)+(item.similarity===undefined?'':' / '+item.similarity.toFixed(3)+' similarity');
  b.append(main,detail);
  if(item.text){const line=document.createElement('p');line.className='fine';line.textContent=item.text;list.append(b,line);}else list.append(b);
  b.onclick=()=>show(item);
 }
 if(d.results.length)show(d.results[0]);
}
async function run(){
 if(busy)return;
 mode=$('mode').value;query=$('query').value.trim();thenText=mode==='visual'?$('second').value.trim():'';
 busy=true;$('find').disabled=true;set('status','Searching the local index…');
 $('open-results').hidden=true;
 try{
  const result=await api('/api/open/search',{mode,query,then:thenText,gap:Number($('gap').value)});
  render(result);
  set('status',result.results.length?'Review the actual footage before treating a match as verified.':'No candidate passed this search.');
 }catch(e){set('status',e.message);}
 finally{busy=false;$('find').disabled=false;}
}
$('find').onclick=run;
$('query').onkeydown=e=>{if(e.key==='Enter')run();};
$('mode').onchange=()=>{$('sequence').hidden=$('mode').value==='speech';};
$('play').onclick=()=>{
 if(!selected)return;
 const player=$('video');
 $('frame').hidden=true;player.hidden=false;player.src='/api/open/excerpt/'+selected.id+'/'+current;
 player.addEventListener('loadedmetadata',()=>{player.currentTime=Math.min(1.25,Math.max(0,current/1000-.15));player.play().catch(()=>{});},{once:true});
};
$('second-frame').onclick=()=>{if(selected?.second_ms!==undefined)show(selected,true);};
$('verify').onclick=async()=>{
 if(!selected||!vision)return;
 const at=current;
 const item=selected;
 $('verify').disabled=true;set('verification','Checking nearby source frames with the local vision model…');
 try{
  const result=await api('/api/open/verify',{id:item.id,at_ms:at,query:at===item.second_ms?thenText:query});
  if(item!==selected||at!==current)return;
  set('verification','AI assessment: '+result.verdict.replaceAll('_',' ')+'. '+result.explanation+
   (result.timestamps_ms.length?' Referenced frames: '+result.timestamps_ms.map(sec).join(', ')+'.':''));
 }catch(e){set('verification',e.message);}
 finally{$('verify').disabled=!vision||mode==='speech';}
};
api('/api/open/status').then(d=>{
 vision=!!d.vision_model;
 $('setup').hidden=d.index;$('search-panel').hidden=!d.index;
 set('open-library',d.index?d.videos+' VIDEOS · '+d.frames+' SAMPLED FRAMES':'NO SEMANTIC INDEX');
 if(d.index)set('status',d.settings.sampling+'.'+(vision?' Local vision checker enabled.':' Local vision checker optional.'));
}).catch(e=>set('open-library',e.message));
