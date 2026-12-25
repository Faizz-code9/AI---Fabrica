const $=id=>document.getElementById(id);
const dialog=document.querySelector('dialog');
let stream,photo,run=0,projects,detectTimer=null,detectBusy=false;
let reviewSatin=false,previewEnabled=false,previewObserver;
const samples=['Denim','Satin','Velvet','Lace'];
const icon=(path)=>'<svg aria-hidden="true" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="'+path+'"/></svg>';
const cameraIcon=icon('M3 6h4l2-3h6l2 3h4v15H3z M16 13a4 4 0 1 1-8 0 4 4 0 1 1 8 0');
function stop(){if(detectTimer){clearInterval(detectTimer);detectTimer=null}detectBusy=false;stream?.getTracks().forEach(t=>t.stop());stream=null}
function drawBoxes(canvas,boxes,imgRect){
  if(!canvas)return;
  const rect=imgRect||canvas.getBoundingClientRect();
  const cw=Math.max(1,Math.round(canvas.clientWidth||rect.width));
  const ch=Math.max(1,Math.round(canvas.clientHeight||rect.height));
  const dpr=window.devicePixelRatio||1;
  canvas.width=cw*dpr;canvas.height=ch*dpr;
  const ctx=canvas.getContext('2d');
  ctx.setTransform(dpr,0,0,dpr,0,0);
  ctx.clearRect(0,0,cw,ch);
  const ox=imgRect?imgRect.x:0,oy=imgRect?imgRect.y:0,iw=imgRect?imgRect.w:cw,ih=imgRect?imgRect.h:ch;
  (boxes||[]).forEach(b=>{
    const x=ox+b.x*iw,y=oy+b.y*ih,w=b.w*iw,h=b.h*ih;
    ctx.fillStyle='rgba(217, 70, 42, 0.14)';
    ctx.fillRect(x,y,w,h);
    ctx.strokeStyle='#e04f33';
    ctx.lineWidth=2.5;
    ctx.strokeRect(x,y,w,h);
    // Crisp corner brackets
    const k=Math.min(12,w*0.3,h*0.3);
    ctx.strokeStyle='#fff';ctx.lineWidth=2;
    ctx.beginPath();
    ctx.moveTo(x,y+k);ctx.lineTo(x,y);ctx.lineTo(x+k,y);
    ctx.moveTo(x+w-k,y);ctx.lineTo(x+w,y);ctx.lineTo(x+w,y+k);
    ctx.moveTo(x,y+h-k);ctx.lineTo(x,y+h);ctx.lineTo(x+k,y+h);
    ctx.moveTo(x+w-k,y+h);ctx.lineTo(x+w,y+h);ctx.lineTo(x+w,y+h-k);
    ctx.stroke();
    const tag=`${b.label||'spot'} ${Math.round(b.conf*100)}%`;
    ctx.font='600 11px system-ui,sans-serif';
    const tw=ctx.measureText(tag).width+10;
    const ty=Math.max(0,y-18);
    ctx.fillStyle='#c93b21';
    ctx.fillRect(x,ty,tw,17);
    ctx.fillStyle='#fff';
    ctx.fillText(tag,x+5,ty+12);
  });
}
window.addEventListener('pagehide',stop);
function show(n,html){
  $('step').textContent='0'+n+' / 03';
  [...$('steps').children].forEach((el,i)=>el.classList.toggle('on',i<n));
  previewObserver?.disconnect();
  $('screen').innerHTML='<div class="appear">'+html+'</div>';
  if($('back')) $('back').onclick=home;
}
const back='<button id="back" class="link mt-5">Start over</button>';
function home(){
  ++run;stop();if(photo) URL.revokeObjectURL(photo);photo=null;
  show(1,`<h2>Scan your fabric</h2><p class="muted">Fill the frame with one fabric in natural light. The scanner checks denim, lace, satin and velvet.</p>
  <div id="drop" class="drop">${icon('M12 16V3m-6 6 6-6 6 6M3 15v5h18v-5')}
  <strong>Drop a fabric photo here</strong><small>JPG, PNG or WebP · Up to 10 MB</small>
  <input type="file" id="file" accept="image/jpeg,image/png,image/webp" hidden>
  <button class="primary mt-1" id="browse">Choose photo &nbsp; ↗</button></div>
  <button id="camera" class="outlineBtn flex items-center justify-center gap-2 w-full">${cameraIcon} Use camera</button>
  <div class="text-center mt-5"><button class="link" id="manual">I know my fabric</button></div><div id="error" role="alert"></div>`);
  $('browse').onclick=()=>$('file').click();
  $('file').onchange=e=>scan(e.target.files[0]);
  $('drop').ondragover=e=>{e.preventDefault();$('drop').classList.add('over')};
  $('drop').ondragleave=()=>$('drop').classList.remove('over');
  $('drop').ondrop=e=>{e.preventDefault();scan(e.dataTransfer.files[0])};
  $('camera').onclick=camera;
  $('manual').onclick=()=>details([], '');
}
function fail(message){home();$('error').className='warning';$('error').textContent=message}
async function camera(){
  const ticket=++run;
  show(1,`<h2>Frame your fabric</h2>
    <p class="muted">Fill the square with one fabric. ${previewEnabled?'Boxes suggest possible holes or stains. ':''}Check the fabric by hand too.</p>
    <div class="viewfinder"><video aria-label="Live fabric preview" autoplay playsinline muted></video><canvas class="boxOverlay" id="liveBoxes"></canvas>${previewEnabled?'<span id="liveBadge">Scanning live…</span>':''}</div>
    <p id="cameraTip" role="status">Starting camera…</p>
    <button class="primary w-full mt-3" id="snap" disabled>Take photo</button>`+back);
  $('screen').scrollIntoView({block:'nearest'});
  try{
    const live=await navigator.mediaDevices.getUserMedia({video:{facingMode:'environment',width:{ideal:1280},height:{ideal:960}},audio:false});
    if(ticket!==run){live.getTracks().forEach(t=>t.stop());return}
    stream=live;
    const video=document.querySelector('video');
    video.srcObject=stream; await video.play();
    if(ticket!==run)return;
    $('cameraTip').textContent='Use even light and hold still until the texture looks sharp.';
    $('snap').disabled=false;
    // Live YOLOv8n spot/stain detection overlay (~750 ms cadence, non-overlapping requests).
    const probe=document.createElement('canvas');
    const liveCanvas=$('liveBoxes');
    const liveBadge=$('liveBadge');
    const unavailable=()=>{
      if(ticket!==run||!stream)return;
      clearInterval(detectTimer);
      drawBoxes(liveCanvas,[]);
      liveBadge.className='';
      liveBadge.textContent='Live check unavailable';
    };
    const tickDetect=()=>{
      if(ticket!==run||!stream||detectBusy||!video.videoWidth)return;
      const vw=video.videoWidth,vh=video.videoHeight,side=Math.min(vw,vh);
      if(side<150)return;
      detectBusy=true;
      probe.width=probe.height=Math.min(side,640);
      probe.getContext('2d').drawImage(video,(vw-side)/2,(vh-side)/2,side,side,0,0,probe.width,probe.height);
      probe.toBlob(async blob=>{
        if(!blob||ticket!==run){detectBusy=false;return}
        try{
          const res=await fetch('/detect',{method:'POST',body:blob});
          if(ticket!==run||!stream)return;
          if(!res.ok)return unavailable();
          const out=await res.json();
          if(ticket!==run||!stream)return;
          if(!out.enabled)return unavailable();
          drawBoxes(liveCanvas,out.boxes);
          if(liveBadge){
            const n=out.boxes.length;
            liveBadge.className=n?'spot':'';
            liveBadge.textContent=n?`${n} possible defect${n>1?'s':''}`:'No areas flagged';
          }
        }catch{unavailable()}finally{if(ticket===run)detectBusy=false}
      },'image/jpeg',.82);
    };
    if(previewEnabled){
      detectTimer=setInterval(tickDetect,750);
      setTimeout(tickDetect,250);
    }
    $('snap').onclick=()=>{
      const w=video.videoWidth,h=video.videoHeight,side=Math.min(w,h);
      if(side<150)return fail('Camera resolution is too low. Choose a higher-resolution photo.');
      $('snap').disabled=true;
      const c=document.createElement('canvas');
      c.width=c.height=Math.min(side,1600);
      c.getContext('2d').drawImage(video,(w-side)/2,(h-side)/2,side,side,0,0,c.width,c.height);
      stop();
      c.toBlob(blob=>{if(ticket===run)scan(blob)},'image/jpeg',.94);
    };
  }catch(err){
    if(ticket!==run)return;
    fail(err.name==='NotAllowedError'?'Check camera permissions or choose a saved photo.':
      err.name==='NotReadableError'?'Close other apps using your camera and try again.':
      'Camera unavailable. Choose a saved photo or select your fabric manually.');
  }
}
async function scan(blob){
  if(!blob||blob.size>10485760)return fail('Choose an image up to 10 MB.');
  home();const ticket=run;
  photo=URL.createObjectURL(blob);
  show(1,'<h2>Reading the texture…</h2><div class="scan"><img alt="Fabric being analyzed" src="'+photo+'"></div><p>Comparing your photo with four fabric styles.</p>'+back);
  try{
    const response=await fetch('/scan',{method:'POST',body:blob});
    if(response.status===401)return location.replace('/?mode=login');
    const data=await response.json();
    if(ticket!==run)return;
    if(!response.ok)return fail(data.detail);
    const hasBoxes=(data.boxes||[]).length>0;
    details(data.matches,data.warning,'',[],(hasBoxes||data.defect?.flagged)?1:0,data.scores||{},data.defect||null,data.boxes||[]); refreshDashboard();
  }catch{if(ticket===run)fail('Scan unavailable. Retry or select your fabric manually.')}
}
const styleCue={
  Denim:'Look for fine diagonal lines. If you feel raised, velvety ribs running in parallel, check Corduroy instead.',
  Satin:'Tilt it in the light. Look for a smooth face with a moving highlight. If it is sheer and grainy, check Chiffon.',
  Chiffon:'Hold it against the light. Look for a sheer, lightweight weave and a slightly grainy feel.',
  Velvet:'Brush the surface both ways. A short, dense pile often changes shade with direction.',
  Lace:'Look for a decorative pattern formed by connected threads and open spaces.',
  Mesh:'Look for a regular network of small openings.',
  Corduroy:'Feel for parallel raised ribs running along the fabric.',
  Fleece:'Check for a soft, fuzzy surface that feels warm and springy.',
  Knitted:'Gently stretch the piece and look for interlocking loops.',
  'Terry Cloth':'Look for tiny raised loops like those on a bath towel.'
};
function details(matches,warning,chosen='',size=[],condition=0,scores={},defect=null,boxes=[]){
  if(warning==='Possible non-fabric photo')warning='We could not isolate a fabric texture. Fill the frame with one fabric';
  if(warning==='Possible unsupported fabric')warning='No clear match among denim, lace, satin and velvet';

  const hasScores=scores&&Object.keys(scores).length>0;
  const chipText=(m,i)=>{
    if(hasScores&&typeof scores[m]==='number'){
      const pct=Math.round(scores[m]*100);
      return `${i+1} · ${m} <span class="pct">${pct}%</span>`;
    }
    return `${i+1} · ${m}`;
  };
  const nBoxes=(boxes||[]).length;
  const defectKinds=[...new Set((boxes||[]).map(b=>b.label).filter(Boolean))].join(', ');
  const defectBanner=nBoxes
    ?'<aside id="defectCheck" class="warning"><strong>'+nBoxes+' possible defect'+(nBoxes>1?'s':'')+' highlighted'+(defectKinds?' ('+defectKinds+')':'')+'.</strong> Measure only undamaged areas — you can change Condition below.</aside>'
    :(defect?.flagged?'<aside id="defectCheck" class="warning"><strong>Possible spot or stain detected ('+Math.round(defect.score*100)+'%).</strong> Inspect the fabric before measuring — you can change Condition below.</aside>':'');
  stop();
  show(2,`<h2>Check your fabric</h2>
  ${photo?'<div class="scanPreviewWrap"><img id="previewImg" alt="Selected fabric" src="'+photo+'"><canvas class="boxOverlay" id="scanBoxes"></canvas></div>':''}
  ${defectBanner}
  ${reviewSatin && matches[0]==='Satin'?'<aside id="satinCheck" class="warning"><strong>Check the fabric in the light.</strong> Satin often has a smooth, glossy face. If the piece is sheer and slightly grainy, it may be chiffon. <button type="button" class="link" id="chooseChiffon">Select Chiffon</button> or <button type="button" class="link" id="retry">try a sharper photo</button>.</aside>':''}
  ${warning?'<p class="warning"><span id="scanWarning"></span> Choose manually or <button class="link" id="retry">try another photo</button>.</p>':''}
  ${matches.length?'<p class="muted text-sm">Closest looks, in order. Confirm by sight and touch.</p><div class="flex flex-wrap gap-2 mt-3">'+matches.map((m,i)=>'<button type="button" class="chip" data-label="'+m+'">'+chipText(m,i)+'</button>').join('')+'</div>':''}
  <p class="text-xs muted mt-2">${hasScores?'Relative visual scores — not fibre %.':'A photo can suggest a style but cannot confirm fibre content.'}</p><form id="measure"><label>Fabric style<select required id="fabric"><option value="">Choose a style</option>${styles().map(x=>'<option>'+x+'</option>').join('')}</select></label>
  <p id="styleCue" class="text-sm muted mt-2" aria-live="polite" hidden></p>
  <label>Condition<select id="condition"><option>Clean and intact</option><option>Some damage</option><option>Needs cleaning or repair</option></select></label>
  <p class="text-sm muted mt-4" id="tip">Measure one usable rectangle, excluding holes and seams.</p>
  <div class="grid grid-cols-2 gap-4" id="dimensions">${['Width','Height'].map((s,i)=>'<label>'+s+' (cm)<input type="number" id="d'+i+'" min="0.1" max="10000" step="0.1" required value="'+(size[i]||'')+'"></label>').join('')}</div>
  <p id="fitPreview" class="text-sm mt-3" role="status" hidden></p>
  <button class="primary w-full mt-5" id="find">Find a project →</button></form>${back}`);
  if($('scanWarning')) $('scanWarning').textContent=warning.replace(/[.]+$/,'')+'.';
  if(nBoxes&&$('previewImg')&&$('scanBoxes')){
    const paint=()=>{
      const img=$('previewImg'),cvs=$('scanBoxes');
      if(!img||!cvs||!img.naturalWidth)return;
      const cw=cvs.clientWidth,ch=cvs.clientHeight;
      const ir=img.naturalWidth/img.naturalHeight,cr=cw/Math.max(1,ch);
      let iw=cw,ih=ch,ox=0,oy=0;
      if(ir>cr){ih=cw/ir;oy=(ch-ih)/2}else{iw=ch*ir;ox=(cw-iw)/2}
      drawBoxes(cvs,boxes,{x:ox,y:oy,w:iw,h:ih});
    };
    if($('previewImg').complete)paint(); else $('previewImg').onload=paint;
    previewObserver=new ResizeObserver(paint);
    previewObserver.observe($('previewImg'));
  }
  if($('retry')) $('retry').onclick=home;
  if($('chooseChiffon')) $('chooseChiffon').onclick=()=>{
    $('fabric').value='Chiffon';
    $('fabric').dispatchEvent(new Event('change'));
    $('fabric').focus();
  };
  const previewFit=()=>{
    const msg=$('fitPreview'),label=$('fabric').value;
    const ready=label&&$('condition').selectedIndex!==2&&$('d0').validity.valid&&$('d1').validity.valid;
    msg.hidden=!ready;
    if(!ready){msg.textContent='';$('find').textContent='Find a project →';return}
    const count=fittingProjects(label,+$('d0').value,+$('d1').value).length;
    msg.textContent=count?(count===1?'1 project fits':count+' projects fit')+' this rectangle.':
      'No pattern fits this size. You can still use the scrap.';
    $('find').textContent=count?'See fitting projects →':'See a scrap idea →';
  };
  $('dimensions').oninput=previewFit;
  const syncChips=()=>{
    const cur=$('fabric').value;
    const cue=$('styleCue');
    cue.textContent=styleCue[cur]||'';
    cue.hidden=!cue.textContent||Boolean(cur==='Satin'&&$('satinCheck'));
    previewFit();
    document.querySelectorAll('.chip').forEach(b=>{
      const on=b.dataset.label===cur;
      b.classList.toggle('active',on);
      b.setAttribute('aria-pressed',on?'true':'false');
    });
  };
  $('fabric').value=chosen;
  syncChips();
  $('fabric').onchange=syncChips;
  document.querySelectorAll('.chip').forEach(b=>b.onclick=()=>{$('fabric').value=b.dataset.label;syncChips()});
  $('condition').onchange=()=>{
    const pause=$('condition').selectedIndex===2;
    $('tip').textContent=pause?'Clean or repair the piece first, then measure it again.':$('condition').selectedIndex?'Measure only the largest undamaged rectangle.':'Measure one usable rectangle, excluding holes and seams.';
    $('dimensions').hidden=$('find').hidden=pause;
    $('find').disabled=pause;
    previewFit();
  };
  $('condition').selectedIndex=condition; $('condition').onchange();
  $('measure').onsubmit=e=>{
    e.preventDefault();if($('find').disabled)return;
    const label=$('fabric').value,w=+$('d0').value,h=+$('d1').value;
    const savedCondition=$('condition').selectedIndex;
    const options=fittingProjects(label,w,h);
    const plan=options.length?
      '<div class="mt-4"><strong>'+options.length+' fitting '+(options.length===1?'project':'projects')+'</strong><p class="text-sm muted">'+(options.length>1?'The largest cut comes first. ':'')+'Times are estimates.</p></div>'+
      '<div class="options">'+options.map(key=>option(key)).join('')+'</div><div id="chosenGuide"></div>':
      '<h2>Save this small piece</h2><p>None of the five '+label.toLowerCase()+' patterns fits this rectangle. Try a scrap collage instead.</p><ol class="list-decimal pl-5 mt-5"><li>Arrange scraps on a backing cloth.</li><li>Overlap raw edges.</li><li>Secure each piece with small stitches.</li></ol>';
    const summary='<p class="muted mt-4 text-sm">'+(matches.length?'First match: '+matches[0]+' · ':'')+'Selected: '+label+' · '+w+' × '+h+' cm</p>';
    const actions='<div id="feedback" class="mt-4 text-sm" aria-live="polite"></div>';
    show(3,summary+plan+(options.length?actions:'')+'<button class="primary w-full mt-6" id="edit">Change fabric or size</button>'+back);
    let choice;
    const votes=new Map();
    const renderFeedback=()=>{
      const panel=$('feedback'),status=votes.get(choice);
      panel.textContent=status==='sent'?'Thanks for your feedback.':status==='pending'?'Saving feedback…':'';
      if(status!=='sent'&&status!=='pending'){
        panel.innerHTML=(status==='failed'?'Could not save. Try again. ':'')+
          'Is this project useful for your piece? <button class="link" data-vote="yes">Yes</button> / <button class="link" data-vote="no">No</button>';
      }
    };
    const select=key=>{
      choice=key;
      document.querySelectorAll('[data-option]').forEach(btn=>btn.setAttribute('aria-pressed',String(btn.dataset.option===key)));
      const fit=fitProject(key,w,h);
      const [,a,b]=projects[key];
      const [across,down]=fit.rotated?[b,a]:[a,b];
      const remaining=Math.max(0,Math.round((w*h-a*b)*100)/100);
      const note=remaining===0?'Exact fit.':remaining.toLocaleString('en-US')+' cm² left after cutting.';
      $('chosenGuide').innerHTML='<div class="appear"><p id="fitNote" class="mt-4 text-sm" role="status">'+
        'The '+across+' × '+down+' cm cut fits your '+w+' × '+h+' cm '+(savedCondition?'undamaged area':'piece')+'. '+note+
        '</p>'+guide(key,fit)+'</div>';
      renderFeedback();
    };
    if(options.length)select(options[0]);
    document.querySelectorAll('[data-option]').forEach(btn=>btn.onclick=()=>{select(btn.dataset.option);$('chosenGuide').scrollIntoView({block:'nearest'})});
    $('screen').scrollIntoView({block:'start'});
    if(options.length)$('feedback').onclick=async e=>{
      const b=e.target.closest('[data-vote]');
      if(!b)return;
      const key=choice,panel=$('feedback');
      votes.set(key,'pending');
      renderFeedback();
      const ok=await refreshDashboard('/feedback',{label:key,value:b.dataset.vote==='yes'});
      votes.set(key,ok?'sent':'failed');
      if(panel.isConnected&&choice===key)renderFeedback();
    };
    $('edit').onclick=()=>details(matches,warning,label,[w,h],savedCondition,scores,defect,boxes);
  };
}
const styleOf=key=>key.split(':')[0];
function fittingProjects(label,w,h){
  const area=key=>projects[key][1]*projects[key][2];
  return Object.keys(projects)
    .filter(key=>styleOf(key)===label&&fitProject(key,w,h))
    .sort((a,b)=>area(b)-area(a)||projects[a][4]-projects[b][4]);
}
function fitProject(key,w,h){
  const [,a,b]=projects[key];
  if(w>=a && h>=b)return {rotated:false};
  if(w>=b && h>=a)return {rotated:true};
  return null;
}
const styles=()=>Object.keys(projects).filter(k=>!k.includes(':')).sort();
const previewRows=['Denim','Lace','Velvet','Satin','Corduroy','Fleece','Mesh','Chiffon','Knitted','Terry Cloth'];
function preview(key){
  const row=previewRows.indexOf(styleOf(key)), col=Number(key.split(':')[1]||0);
  const sheet=row<5?'pic-a':'pic-b';
  return '<span aria-hidden="true" class="productPic '+sheet+'" style="background-position:'+col*25+'% '+(row%5)*25+'%"></span>';
}
function option(key){
  const [title,w,h,,time]=projects[key];
  return '<button data-option="'+key+'">'+preview(key)+'<strong>'+title+'</strong><small>'+w+' × '+h+' cm · '+time+' min</small></button>';
}
function guide(label,fit){
  const [name,w,h,steps,minutes,supplies]=projects[label];
  const [across,down]=fit?.rotated?[h,w]:[w,h];
  const scale=Math.min(155/across,100/down),x=across*scale,y=down*scale;
  return `<figure class="finished">${preview(label)}<figcaption>AI illustration · Actual results may vary</figcaption></figure><h2>${name}</h2><p>${styleOf(label)} · Cut one ${w} × ${h} cm piece</p>
  <p class="muted text-sm mt-2">About ${minutes} min · ${minutes>=35?'Intermediate':'Beginner'}</p>
  <p class="mt-2 text-sm"><strong>Gather</strong> · ${supplies}. Keep scissors, a ruler and sewing supplies nearby.</p>
  ${fit?.rotated?'<p class="warning" id="rotateGuide">Turn the pattern 90° to fit. Check the grain, stretch and pile before cutting.</p>':''}
  <svg class="mt-4 w-full rounded-xl bg-[#eff3e9]" viewBox="0 0 320 148" role="img" aria-label="Cutting layout, ${across} by ${down} centimetres">
  <g transform="translate(${160-x/2} ${80-y/2})"><rect width="${x}" height="${y}" fill="#36725f" rx="2"/>
  <rect x="4" y="4" width="${x-8}" height="${y-8}" stroke="#fff" fill="none" stroke-dasharray="3 3"/>
  <text x="${x/2}" y="-9" font-size="11" text-anchor="middle">${across} cm</text><text x="${x+9}" y="${y/2+4}" font-size="11">${down} cm</text></g></svg>
  <button class="outlineBtn mt-4" data-save="${label}">${saveText(label)}</button> <button class="link ml-2 mt-3" data-download="${label}">Download guide</button>
  <h3>How to make it</h3><ol class="list-decimal pl-5 space-y-2">${steps.split(/\. /).map(s=>'<li>'+s.replace(/\.?$/,'.')+'</li>').join('')}</ol><small class="block mt-4">Check the grain and stretch before cutting. Allow for any extra lining or trim.</small>`;
}
function modal(html){$('content').innerHTML=html;if(!dialog.open)dialog.showModal();dialog.scrollTop=0}
$('close').onclick=()=>dialog.close();
$('how').onclick=()=>modal('<h2>How it works</h2><h3>1. Scan</h3>Use a photo of one fabric. The model compares denim, lace, satin and velvet. A visual match cannot verify fibre composition.<h3>2. Confirm</h3>Pick a suggestion or choose from ten styles. Measure the usable area.<h3>3. Make</h3>Check your cutting diagram and follow the sewing guide.');
$('credits').onclick=()=>modal('<h2>Studio credits</h2><p>Visual suggestions use <a class="link" href="https://huggingface.co/Marqo/marqo-fashionCLIP">Marqo FashionCLIP</a> on this computer.</p><p class="mt-4">Sample swatches from <a class="link" href="https://github.com/kolon3d-prog/FabNet-3k">FabNet-3k</a> by Isadchenko Yevhen (2026), <a class="link" href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Thumbnails cropped for display.</p>');
function library(filter='All fabrics'){
  modal('<h2>Project library</h2><p class="muted">50 guides · Five ideas per fabric · AI illustrations</p><label>Filter by fabric<select id="category">'+['All fabrics',...styles()].map(l=>'<option>'+l+'</option>').join('')+'</select></label><div id="cards"></div>');
  const render=()=>{
    const fabric=$('category').value;
    $('cards').innerHTML=Object.entries(projects).filter(([l])=>fabric==='All fabrics'||styleOf(l)===fabric).map(([key,[name,w,h,,time]])=>'<button data-project="'+key+'" class="historyItem">'+preview(key)+'<span><strong>'+name+'</strong><small class="block">'+styleOf(key)+' · '+w+' × '+h+' cm</small></span><small>'+time+' min ↗</small></button>').join('');
    document.querySelectorAll('[data-project]').forEach(b=>b.onclick=()=>{modal(guide(b.dataset.project)+'<button id="list" class="link block mt-4">Back to library</button>');$('list').onclick=()=>library(fabric)});
  };
  $('category').value=filter;
  $('category').onchange=render;
  render();
}
document.addEventListener('click',e=>{
  const btn=e.target.closest('[data-download]');
  if(!btn)return;
  const key=btn.dataset.download;
  const [title,w,h,steps,time,materials]=projects[key];
  const rotation=btn.closest('#chosenGuide')?.querySelector('#rotateGuide')?.textContent;
  const text=[title,styleOf(key)+' · '+w+' × '+h+' cm · about '+time+' min',materials,'',steps,'',rotation||'Check grain and stretch before cutting.','Textile Loop AI'].join('\n');
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([text],{type:'text/plain;charset=utf-8'}));
  a.download=title+'.txt';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
});
$('library').onclick=()=>library();
async function init(){
  try{
    const res=await fetch('/projects');
    reviewSatin=res.headers.get('X-Fabric-Review')==='satin';
    previewEnabled=res.headers.get('X-Defect-Preview')==='hole,stain';
    if(res.status===401)return location.replace('/?mode=login');
    projects=await res.json();
    await refreshDashboard();
    home();
    // Preload both project preview sprite sheets so step 03 renders instantly.
    ['/projects-a.png','/projects-b.png'].forEach(u=>{const i=new Image();i.src=u});
    samples.forEach((label,i)=>{
      const b=document.createElement('button');
      b.className='swatch';b.style.cssText='--r:'+[-12,-4,5,13][i]+'deg;--y:'+([0,-9,-9,0][i])+'px;--d:'+i*.08+'s';
      b.innerHTML='<img alt="" src="/sample/'+label+'"><span>'+label+'</span>';
      b.onclick=async()=>{try{const r=await fetch('/sample/'+label);if(!r.ok)throw Error();scan(await r.blob());if(innerWidth<1024)$('screen').scrollIntoView({block:'center'})}catch{fail('Sample unavailable. Try a different photo.')}};
      $('fan').append(b);
    });
  }catch{$('screen').textContent='Cannot load the local project library. Restart server.py and refresh this page.'}
}

$('logout').onclick=async()=>{
  try{
    const res=await fetch('/logout',{method:'POST'});
    if(!res.ok)throw Error();
    stop();document.body.classList.add('signed-out');
    setTimeout(()=>location.replace('/?mode=login'),matchMedia('(prefers-reduced-motion: reduce)').matches?0:320);
  }catch{modal('<h2>Sign-out failed</h2>Please check the local server and try again.')}
};
window.addEventListener('pageshow',e=>{if(e.persisted)location.reload()});
let dashboard={saved:[],history:[],name:'',count:0};
const saveText=label=>dashboard.saved.includes(label)?'Saved · Remove':'Save project';
async function refreshDashboard(path='/dashboard',payload){
  try{
    const res=await fetch(path,payload?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)}:{});
    if(res.status===401){location.replace('/?mode=login');return false}
    if(!res.ok)throw Error();
    dashboard=await res.json();
    $('username').textContent=dashboard.name;
    $('total').textContent=dashboard.count;
    $('savedCount').textContent=dashboard.saved.length;
    document.querySelectorAll('[data-save]').forEach(b=>b.textContent=saveText(b.dataset.save));
    return true;
  }catch{modal('<h2>Could not update your account</h2>Check the local connection and try again.');return false}
}
document.addEventListener('click',async e=>{
  const b=e.target.closest('[data-save]');
  if(!b)return;
  const label=b.dataset.save;
  b.disabled=true;
  await refreshDashboard('/saved',{label,value:!dashboard.saved.includes(label)});
  b.disabled=false;
});
$('profileBtn').onclick=()=>{
  modal('<h2>Your profile</h2><p id="address" class="muted break-all"></p><form id="rename"><label>Display name<input id="display" required maxlength="60"></label><button class="primary mt-5">Save changes</button></form>');
  $('address').textContent=dashboard.email;
  $('display').value=dashboard.name;
  $('rename').onsubmit=async e=>{
    e.preventDefault();
    const name=$('display').value.trim();
    if(!name){$('display').value='';$('display').reportValidity();return}
    if(await refreshDashboard('/profile',{name}))dialog.close();
  };
};
$('history').onclick=()=>{
  modal('<h2>Recent scans</h2><p class="muted">'+(dashboard.count?'Last ten scans, including sample photos. Choose a result to review the suggested styles.':'Your scan results will appear here. Try a sample or upload a photo.')+'</p>'+
  dashboard.history.map((item,i)=>'<button class="historyItem" data-review="'+i+'"><strong>'+(item.matches[0]||'No clear match')+'</strong><small>'+new Date(item.created*1000).toLocaleString()+' ↗</small></button>').join(''));
  document.querySelectorAll('[data-review]').forEach(b=>b.onclick=()=>{
    const matches=dashboard.history[b.dataset.review].matches;
    dialog.close();home();details(matches,matches.length?'':'No clear match');
    $('screen').scrollIntoView({block:'center'});
  });
};
function savedProjects(){
  modal('<h2>Saved projects</h2>'+(dashboard.saved.length?dashboard.saved.map(label=>'<button class="historyItem" data-saved="'+label+'">'+preview(label)+'<strong>'+projects[label][0]+'</strong><small>'+styleOf(label)+' ↗</small></button>').join(''):'<p>Use “Save project” in any guide to keep it here.</p>')+'<button class="link mt-5" id="explore">Browse project library</button>');
  $('explore').onclick=()=>library();
  document.querySelectorAll('[data-saved]').forEach(b=>b.onclick=()=>{
    modal(guide(b.dataset.saved)+'<button class="link block mt-4" id="returnSaved">Back to saved projects</button>');
    $('returnSaved').onclick=savedProjects;
  });
}
$('saved').onclick=savedProjects;
$('helpMobile').onclick=()=>$('how').click();
init();
dialog.addEventListener('close',()=>{if(!dialog.open)$('content').replaceChildren()});
