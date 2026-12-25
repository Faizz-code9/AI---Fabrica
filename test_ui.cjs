const {chromium}=require(process.env.PW_PATH || 'playwright');
(async()=>{
const browser=await chromium.launch({channel:'chrome',headless:true,args:['--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream']});
try{
const p=await browser.newPage({viewport:{width:1366,height:850}});
const errors=[];
p.on('pageerror',e=>errors.push(e.message));
p.setDefaultTimeout(18000);
const url=process.env.LOOP_TEST_URL || 'http://127.0.0.1:8793';
const cookie=process.env.LOOP_TEST_URL?'loop_staging_session':'loop_session';
const fixture=file=>require('node:path').join(__dirname,file);
const assert=require('node:assert/strict');
const email='sample@example.test',password=require('node:crypto').randomUUID();
await p.goto(url);
await p.emulateMedia({reducedMotion:'reduce'});
assert.equal(await p.locator('.shell').evaluate(el=>getComputedStyle(el).animationName),'none');
await p.emulateMedia({reducedMotion:'no-preference'});
assert.equal((await p.request.get(url+'/projects')).status(),401);
assert.equal((await p.request.post(url+'/scan')).status(),401);
await p.waitForTimeout(850);
await p.screenshot({path:'registration.png'});
await p.click('#login');await p.waitForTimeout(500);
await p.setViewportSize({width:390,height:844});
await p.screenshot({path:'signin-mobile.png',fullPage:true});
await p.click('#register');
await p.fill('#name','Test user');await p.fill('#email',email);await p.fill('#password',password);
await p.click('#submit');await p.waitForURL(url+'/studio');
const session=(await p.context().cookies()).find(c=>c.name===cookie);
assert(session.httpOnly);
await p.reload();await p.click('#logout');await p.waitForURL(url+'/?mode=login');
assert.equal((await p.request.get(url+'/projects',{headers:{Cookie:cookie+'='+session.value}})).status(),401);
assert.equal((await p.request.post(url+'/register',{data:{email,password,name:'Test user'}})).status(),409);
await p.fill('#email',email);await p.fill('#password','incorrect password');await p.click('#submit');await p.waitForSelector('#message:not(:empty)');
assert.match(await p.innerText('#message'),/incorrect/);
await p.fill('#password',password);await p.click('#submit');await p.waitForURL(url+'/studio');
console.log('Account flow passed');
await p.setViewportSize({width:1366,height:850});
await p.waitForSelector('.swatch');await p.waitForTimeout(1300);
for(const width of [320,375,390,768,1366]){
  await p.setViewportSize({width,height:850});
  assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'Studio overflow at '+width);
}
const catalog=await (await p.request.get(url+'/projects')).json();
const dimensionsChecked=await p.evaluate(data=>{
  let count=0;
  for(const [key,[title,w,h,steps,time,materials]] of Object.entries(data)){
    if(!title||!steps||!materials||!(time>0&&w>0&&h>0))throw Error('Incomplete guide '+key);
    for(const [a,b] of [[w,h],[h,w],[w-.1,h],[w,h-.1],[h-.1,w],[h,w-.1],[w+.1,h+.1]]){
      const result=fitProject(key,a,b);
      const expected=Math.min(a,b)>=Math.min(w,h)&&Math.max(a,b)>=Math.max(w,h);
      const style=key.split(':')[0], ranked=fittingProjects(style,a,b);
      const areas=ranked.map(id=>data[id][1]*data[id][2]);
      if(ranked.includes(key)!==expected||ranked.some((id,i)=>id.split(':')[0]!==style||areas[i]>areas[i-1]))
        throw Error('Recommendation mismatch '+key);
      if(Boolean(result)!==expected)throw Error('Size mismatch '+key);
      if(result){
        const div=document.createElement('div');
        div.innerHTML=guide(key,result);
        const [across,down]=Array.from(div.querySelectorAll('svg text'),el=>parseFloat(el.textContent));
        if(!(across<=a&&down<=b&&across*down===w*h))throw Error('Cut diagram '+key);
      }
      count++;
    }
  }
  return count;
},catalog);
assert.equal(dimensionsChecked,350);
console.log('PASS 350 size checks across 50 projects and five screen widths');
await p.screenshot({path:'desktop-check.png'});
// Exercise the same steps as the paper-pattern trials, including changes after a result.
await p.setViewportSize({width:320,height:800});
await p.click('#manual');
await p.selectOption('#fabric','Denim');
await p.selectOption('#condition',{index:1});
await p.fill('#d0','14');
await p.fill('#d1','16');
await p.click('#find');
assert.equal(await p.innerText('#chosenGuide h2'),'Patch pocket');
assert.match(await p.innerText('#fitNote'),/undamaged area.*Exact fit/);
assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
await p.click('#edit');
assert.equal(await p.inputValue('#condition'),'Some damage');
await p.fill('#d0','13.9');
await p.click('#find');
assert.equal(await p.locator('[data-option="Denim"]').count(),0);
assert.equal(await p.innerText('#chosenGuide h2'),'Mug coaster');
await p.click('#edit');
await p.fill('#d0','13');
await p.fill('#d1','13');
await p.click('#find');
assert.equal(await p.innerText('#chosenGuide h2'),'Mug coaster');
assert.match(await p.innerText('#fitNote'),/Exact fit/);
assert.match(await p.innerText('#chosenGuide'),/11 cm square/);
await p.click('#edit');
await p.fill('#d0','12.9');
await p.click('#find');
assert.equal(await p.locator('[data-option]').count(),0);
assert.match(await p.innerText('#screen'),/collage/);
await p.click('#back');
await p.setViewportSize({width:1366,height:850});
console.log('PASS pocket and coaster boundaries, intact-area editing and scrap fallback');
if(process.env.LOOP_TEST_URL){
  await p.setInputFiles('#file',{name:'broken.jpg',mimeType:'image/jpeg',buffer:Buffer.from('bad')});
  await p.waitForSelector('#error:not(:empty)');
  await p.setInputFiles('#file',fixture('datasets/phone_test/kaggle/fleece_D2_fleece117.jpg'));
  await p.click('#retry');
  await p.setInputFiles('#file',fixture('phases/phase1/wikimedia/Denim_006.jpg'));
  await p.waitForSelector('#fabric');
  await p.click('#back');
  await p.setViewportSize({width:390,height:844});
  await p.setInputFiles('#file',fixture('datasets/holdout/Chiffon_00.jpg'));
  await p.waitForSelector('#satinCheck');
  assert.equal(await p.inputValue('#fabric'),'');
  assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  await p.click('#chooseChiffon');
  assert.equal(await p.inputValue('#fabric'),'Chiffon');
  await p.click('#retry');
  await p.setInputFiles('#file',fixture('demo/09_defect_stain_flagged.jpg'));
  await p.waitForSelector('#fabric');
  assert.match(await p.innerText('#screen'),/possible spot or stain/i);
  assert.equal(await p.inputValue('#condition'),'Some damage');
  await p.click('#back');
  for(const [file,label] of [['10_defect_hole','hole'],['11_defect_stain','stain']]){
    await p.setInputFiles('#file',fixture('demo/'+file+'.jpg'));
    await p.waitForSelector('#fabric');
    assert((await p.textContent('#screen')).includes(label),file+' missing defect warning');
    assert.equal(await p.inputValue('#condition'),'Some damage');
    await p.waitForFunction(()=>{
      const c=document.querySelector('#scanBoxes');
      return c && c.getContext('2d').getImageData(0,0,c.width,c.height).data.some(v=>v);
    });
    await p.click('#back');
  }
  // Feed real photo pixels through Chrome's video, crop and JPEG pipeline.
  // No physical camera or prerecorded detector responses are used.
  for(const [file,label] of [['10_defect_hole','hole'],['11_defect_stain','stain'],['01_denim_swatch',null]]){
    const data=require('node:fs').readFileSync(fixture('demo/'+file+'.jpg')).toString('base64');
    await p.evaluate(async data=>{
      const img=new Image();
      img.src='data:image/jpeg;base64,'+data;
      await img.decode();
      const c=document.createElement('canvas');
      c.width=img.width;c.height=img.height;
      const paint=()=>c.getContext('2d').drawImage(img,0,0);
      window.originalCamera??=navigator.mediaDevices.getUserMedia;
      navigator.mediaDevices.getUserMedia=async()=>{
        const video=c.captureStream(10);
        window.paintTimer=setInterval(paint,100);
        return video;
      };
    },data);
    const detection=p.waitForResponse(r=>r.url().endsWith('/detect'));
    await p.click('#camera');
    const {enabled,boxes}=await (await detection).json();
    assert(enabled);
    if(label)assert(boxes.some(b=>b.label===label),file+' live '+JSON.stringify(boxes));
    else assert.equal(boxes.length,0);
    await p.waitForFunction(expected=>{
      const canvas=document.querySelector('#liveBoxes');
      const painted=canvas.getContext('2d').getImageData(0,0,canvas.width,canvas.height).data.some(v=>v);
      return painted===expected && document.querySelector('#liveBadge').textContent!=='Scanning live…';
    },Boolean(label));
    const liveTrack=await p.locator('video').evaluateHandle(el=>el.srcObject.getVideoTracks()[0]);
    await p.click('#back');
    assert.equal(await liveTrack.evaluate(t=>t.readyState),'ended');
    await p.evaluate(()=>{
      clearInterval(window.paintTimer);
      navigator.mediaDevices.getUserMedia=window.originalCamera;
    });
    console.log('Simulated preview',file,boxes.map(b=>b.label));
  }
  console.log('Hole and stain upload overlays and condition passed');
  await p.setViewportSize({width:1366,height:850});
  console.log('Mobile Satin review, manual correction and retry passed');
  console.log('Corrupt upload, unsupported retry and MPO phone JPEG passed');
}
await p.setInputFiles('#file',fixture('datasets/visual_pilot/Denim_01.jpg'));
await p.waitForSelector('.chip'); console.log(await p.locator('.chip').allTextContents());
if(process.env.LOOP_TEST_URL)assert.match(await p.locator('.chip .pct').first().innerText(),/^\d+%$/);
assert.equal(await p.locator('.chip').first().getAttribute('data-label'),'Denim');
await p.locator('.chip').first().click();
assert.equal(await p.inputValue('#fabric'),'Denim');
assert.match(await p.innerText('#styleCue'),/diagonal/);
assert.match(await p.innerText('#styleCue'),/Corduroy/);
await p.selectOption('#fabric','Corduroy');
assert.match(await p.innerText('#styleCue'),/raised ribs/);
assert.equal(await p.locator('.chip[aria-pressed="true"]').count(),0);
await p.selectOption('#fabric','Satin');await p.fill('#d0','24');await p.fill('#d1','6');
assert.match(await p.innerText('#fitPreview'),/2 projects fit/);
await p.fill('#d1','2');
assert.match(await p.innerText('#fitPreview'),/No pattern/);
await p.selectOption('#condition',{index:2});
assert.equal(await p.isVisible('#fitPreview'),false);
await p.selectOption('#condition',{index:0});await p.fill('#d1','6');
await p.click('#find');await p.waitForSelector('#edit');console.log(await p.locator('#screen h2').textContent());
assert.match(await p.innerText('#rotateGuide'),/90°/);
assert.deepEqual(await p.locator('#chosenGuide svg text').allTextContents(),['24 cm','6 cm']);
assert.match(await p.innerText('#fitNote'),/24 × 6 cm.*Exact fit/);
await p.click('[data-save="Satin"]');await p.waitForFunction(()=>document.querySelector('#savedCount').textContent==='1');
await p.click('[data-vote=yes]');await p.waitForFunction(()=>document.querySelector('#feedback').textContent.includes('Thanks'));
await p.click('#saved');await p.click('[data-saved=Satin]');assert.equal(await p.innerText('dialog h2'),'Ribbon bookmark');await p.click('#close');
await p.click('#edit');await p.selectOption('#condition',{index:2});assert.equal(await p.isVisible('#find'),false);await p.selectOption('#condition',{index:1});await p.fill('#d1','2');await p.click('#find');console.log(await p.locator('#screen h2').textContent());
assert.equal(await p.locator('[data-vote]').count(),0);
await p.click('#back');await p.click('#camera');
await p.waitForSelector('#snap:enabled');
if(process.env.LOOP_TEST_URL){
  const r=await p.waitForResponse(r=>r.url().endsWith('/detect'));
  assert.equal((await r.json()).enabled,true);
  await p.route('**/detect',route=>route.fulfill({status:503,body:''}));
  await p.waitForFunction(()=>document.querySelector('#liveBadge').textContent==='Live check unavailable');
  await p.unroute('**/detect');
}
const frame=await p.locator('video').boundingBox();
assert(Math.abs(frame.width-frame.height)<1);
const track=await p.locator('video').evaluateHandle(el=>el.srcObject.getVideoTracks()[0]);
await p.click('#snap');await p.waitForSelector('#fabric');
assert.equal(await track.evaluate(t=>t.readyState),'ended');
const size=await p.locator('img[alt="Selected fabric"]').evaluate(async img=>{
  await img.decode();return [img.naturalWidth,img.naturalHeight];
});
assert(size[0]===size[1]&&size[0]>=150&&size[0]<=1600);
console.log('Square camera capture and track release passed');
await p.click('#back');await p.setViewportSize({width:390,height:844});await p.waitForTimeout(700);await p.screenshot({path:'mobile-check.png',fullPage:true});
await p.click('#library');assert.equal(await p.locator('[data-project]').count(),50);
assert.equal(await p.locator('#cards .productPic').count(),50);
assert.equal(await p.locator('#cards .productPic').evaluateAll(nodes=>new Set(nodes.map(n=>{
  const style=getComputedStyle(n);
  return style.backgroundImage+' '+style.backgroundPosition;
})).size),50);
for(const sheet of ['a','b'])await p.evaluate(async id=>{const im=new Image();im.src='/projects-'+id+'.png';await im.decode();if(im.width!==im.height)throw Error('Atlas layout')},sheet);
await p.selectOption('#category','Mesh');assert.equal(await p.locator('[data-project]').count(),5);
await p.click('[data-project="Mesh"]');console.log(await p.locator('dialog h2').textContent());await p.click('#close');
await p.locator('.swatch').first().click();await p.waitForSelector('#fabric');console.log(await p.locator('#screen').innerText())
await p.click('#profileBtn');await p.fill('#display','New name');await p.click('#rename button');await p.waitForSelector('dialog',{state:'hidden'});
await p.reload();await p.waitForFunction(()=>document.querySelector('#username').textContent==='New name');
assert.equal(await p.innerText('#savedCount'),'1');
await p.click('#history');await p.click('[data-review="0"]');await p.waitForSelector('#fabric');
const alt=await browser.newContext();
assert.equal((await alt.request.post(url+'/register',{data:{name:'Other',email:'other@example.test',password}})).status(),200);
const other=await (await alt.request.get(url+'/dashboard')).json();assert.equal(other.count,0);assert.deepEqual(other.saved,[]);
console.log('Dashboard checks passed');
await p.selectOption('#fabric','Denim');await p.fill('#d0','40');await p.fill('#d1','45');await p.click('#find');
assert.equal(await p.locator('[data-option]').count(),5);
assert.equal(await p.innerText('#chosenGuide h2'),'Tool roll');
assert.match(await p.innerText('#fitNote'),/38 × 42 cm.*204 cm²/);
await p.click('[data-vote=no]');
await p.waitForFunction(()=>document.querySelector('#feedback').textContent.includes('Thanks'));
await p.click('[data-option="Denim:2"]');assert.equal(await p.innerText('#chosenGuide h2'),'Mug coaster');
assert.equal(await p.locator('[data-vote]').count(),2);
assert.match(await p.innerText('#fitNote'),/1,631 cm²/);
await p.click('#chosenGuide [data-save]');await p.waitForFunction(()=>document.querySelector('#savedCount').textContent==='2');
const download=p.waitForEvent('download');await p.click('#chosenGuide [data-download]');assert.equal((await download).suggestedFilename(),'Mug coaster.txt');
await p.screenshot({path:'project-mobile.png',fullPage:true});
await p.click('#saved');await p.click('[data-saved="Denim:2"]');assert.equal(await p.innerText('dialog h2'),'Mug coaster');
console.log('Project checks passed');
if(process.env.LOOP_TEST_URL){
  await p.click('#close');
  await p.click('#back');
  await p.evaluate(()=>{navigator.mediaDevices.getUserMedia=async()=>{throw new DOMException('Denied','NotAllowedError')}});
  await p.click('#camera');
  await p.waitForSelector('#error:not(:empty)');
  assert.match(await p.innerText('#error'),/permissions/);
  await p.click('#manual');
  assert.equal(await p.inputValue('#fabric'),'');
  console.log('Camera denial and manual fallback passed');
}
assert.deepEqual(errors,[]);
}finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})

