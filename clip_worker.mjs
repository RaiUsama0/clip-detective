import fs from 'node:fs';
import {env,RawImage,AutoTokenizer,AutoProcessor,CLIPVisionModelWithProjection,CLIPTextModelWithProjection} from '@huggingface/transformers';
const id='Xenova/clip-vit-base-patch32';
if(process.env.CLIPDETECTIVE_MODEL_CACHE)env.cacheDir=process.env.CLIPDETECTIVE_MODEL_CACHE;
const job=JSON.parse(fs.readFileSync(0,'utf8'));
const opts={dtype:'q8',device:'cpu'};
function unpack(t){
 const width=t.dims.at(-1), arr=t.data, out=[];
 for(let i=0;i<arr.length;i+=width)out.push(Array.from(arr.subarray(i,i+width)));
 return out;
}
let result=[];
if(job.mode==='text'){
 const tokenizer=await AutoTokenizer.from_pretrained(id);
 const model=await CLIPTextModelWithProjection.from_pretrained(id,opts);
 const inputs=tokenizer(job.items,{padding:true,truncation:true,max_length:77});
 result=unpack((await model(inputs)).text_embeds);
}else if(job.mode==='images'){
 const proc=await AutoProcessor.from_pretrained(id);
 const model=await CLIPVisionModelWithProjection.from_pretrained(id,opts);
 for(let i=0;i<job.items.length;i+=8){
  const pictures=await Promise.all(job.items.slice(i,i+8).map(p=>RawImage.read(p)));
  const input=await proc(pictures);
  result.push(...unpack((await model(input)).image_embeds));
 }
}else throw Error('Unsupported encoder mode');
process.stdout.write(JSON.stringify(result)+'\n');
