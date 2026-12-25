const $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)];
let job, meta, points=[], label=1, seq=0;
const toast=m=>{const t=$('#toast');t.textContent=m;t.classList.add('show');setTimeout(()=>t.classList.remove('show'),6000)};
const step=n=>{$$('.card').forEach((c,i)=>c.classList.toggle('show',i==n));$$('#steps i').forEach((e,i)=>e.classList.toggle('on',i==n))};
async function api(url,opt){const r=await fetch(url,opt);if(!r.ok){const e=await r.json().catch(()=>({}));throw Error(e.detail||'Request failed')}return r}
const post=(u,b)=>api(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)});
function theme(t){document.documentElement.dataset.theme=t;$('#theme').textContent=t=='dark'?'☀':'☾';try{localStorage.theme=t}catch{}}
let saved;try{saved=localStorage.theme}catch{} theme(saved||'light');
$('#theme').onclick=()=>theme(document.documentElement.dataset.theme=='dark'?'light':'dark');
api('/api/info').then(r=>r.json()).then(i=>$('#gpu').textContent=i.gpu?`● ${i.gpu} · ${i.vram} GB`:'● CPU Lite mode');
step(0);

async function upload(f){
  if(!f)return;
  const d=new FormData();d.append('file',f);d.append('denoise',$('#denoise').checked);
  $('#drop b').textContent='Reading your video…';
  try{
    meta=await (await api('/api/upload',{method:'POST',body:d})).json();job=meta.job;points=[];
    $('#slider').max=meta.frames-1;$('#slider').value=0;step(1);show();
    if(meta.frames>=meta.max)toast(`Only the first ${meta.max} frames will be processed.`);
  }catch(e){toast(e.message)}
  $('#drop b').textContent='Drop a video here or click to choose';$('#file').value='';
}
$('#file').onchange=e=>upload(e.target.files[0]);
const drop=$('#drop');
['dragover','dragleave','drop'].forEach(n=>drop.addEventListener(n,e=>{e.preventDefault();drop.classList.toggle('over',n=='dragover');if(n=='drop')upload(e.dataTransfer.files[0])}));

const cur=()=>+$('#slider').value;
function dots(){$('#dots').innerHTML=points.filter(p=>p.f==cur()).map(p=>`<i class="dot ${p.l?'':'no'}" style="left:${p.x/meta.width*100}%;top:${p.y/meta.height*100}%"></i>`).join('')}
async function show(){
  const i=cur(),n=++seq;$('#fnum').textContent=`Frame ${i+1} of ${meta.frames}`;dots();
  if(!points.some(p=>p.f==i)){$('#img').src=`/api/frame/${job}/${i}`;return}
  $('#wait').style.display='block';
  try{const b=await (await post(`/api/mask/${job}/${i}`,points)).blob();if(n==seq){URL.revokeObjectURL($('#img').src);$('#img').src=URL.createObjectURL(b)}}
  catch(e){toast(e.message)}
  $('#wait').style.display='none';
}
$('#slider').oninput=show;
$('#img').onclick=e=>{const r=e.target.getBoundingClientRect();points.push({f:cur(),x:(e.clientX-r.left)/r.width*meta.width,y:(e.clientY-r.top)/r.height*meta.height,l:label});show()};
$$('[data-l]').forEach(b=>b.onclick=()=>{label=+b.dataset.l;$$('[data-l]').forEach(x=>x.classList.toggle('on',x==b))});
$('#undo').onclick=()=>{points.pop();show()};
$('#clear').onclick=()=>{points=[];show()};
$('#dilate').oninput=e=>$('#dv').textContent=e.target.value;
$$('.again').forEach(b=>b.onclick=()=>{$('#before').pause();$('#after').pause();step(0)});
$('#edit').onclick=()=>{$('#before').pause();$('#after').pause();step(1);show()};

const ring=(p,s)=>{$('#ring').style.setProperty('--p',p);$('#pct').textContent=p+'%';$('#stxt').textContent=s};
$('#go').onclick=async()=>{
  try{
    await post(`/api/run/${job}`,{points,options:{dilate:+$('#dilate').value,fast:$('#fast').checked,deflicker:$('#deflicker').checked,grain:$('#grain').checked,sharpen:$('#sharpen').checked}});
    ring(0,'Starting');step(2);poll();
  }catch(e){toast(e.message)}
};
async function poll(){
  try{
    const s=await (await api(`/api/status/${job}`)).json();ring(s.progress,s.stage);
    if(s.status=='error'){toast(s.stage);step(1);return}
    if(s.status=='done'){
      const t=Date.now(),out=`/api/video/${job}/output?${t}`;
      // the original is re-shown muted on the left of the slider
      $('#before').src=`/api/video/${job}/input?${t}`;$('#after').src=out;$('#dl').href=out;step(3);
      const v=s.insight;$('#honest').hidden=!v;$('#honest').classList.remove('on');
      $('#hinfo').textContent=!v?'Honesty Map unavailable for this clip.':v.real==null?'Nothing was masked.':`Estimate: ${v.real}% of the filled area was visible in another frame; ${100-v.real}% was invented.`;
      $('#issues').innerHTML=(v?.issues||[]).map(q=>`<button data-f="${q.frame}">⚠ Frame ${q.frame+1}: ${q.reason}</button>`).join('');
      $$('#issues button').forEach(b=>b.onclick=()=>{$('#slider').value=b.dataset.f;$('#edit').click()});
      $('#honest').onclick=()=>{const on=$('#honest').classList.toggle('on'),a=$('#after'),at=a.currentTime;a.src=on?`/api/video/${job}/honesty?${t}`:out;a.onloadeddata=()=>{a.currentTime=at;$('#before').currentTime=at;a.play().catch(()=>{});a.onloadeddata=null};
        if(on)toast('Green: likely real background. Orange: invented by AI.')};
      $('#before').play().catch(()=>{});$('#after').play().catch(()=>{});return
    }
  }catch(e){toast(e.message);step(1);return}
  setTimeout(poll,1000);
}
$('#wipe').oninput=e=>$('#cmp').style.setProperty('--x',e.target.value+'%');
$('#play').onclick=()=>{const a=$('#after'),b=$('#before');if(a.paused){b.currentTime=a.currentTime;a.play();b.play()}else{a.pause();b.pause()}};
$('#sound').onclick=()=>{const a=$('#after');a.muted=!a.muted;toast(a.muted?'Sound off':'Sound on')};
