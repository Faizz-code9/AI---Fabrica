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
if(process.env.LOOP_TEST_URL){
  await p.setInputFiles('#file',{name:'broken.jpg',mimeType:'image/jpeg',buffer:Buffer.from('bad')});
  await p.waitForSelector('#error:not(:empty)');
  await p.setInputFiles('#file',fixture('phone_test/kaggle/fleece_D2_fleece117.jpg'));
  await p.click('#retry');
  await p.setInputFiles('#file',fixture('phase1/wikimedia/Denim_006.jpg'));
  await p.waitForSelector('#fabric');
  await p.click('#back');
  await p.setViewportSize({width:390,height:844});
  await p.setInputFiles('#file',fixture('holdout/Chiffon_00.jpg'));
  await p.waitForSelector('#satinCheck');
  assert.equal(await p.inputValue('#fabric'),'');
  assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  await p.click('#chooseChiffon');
  assert.equal(await p.inputValue('#fabric'),'Chiffon');
  await p.click('#retry');
  await p.setViewportSize({width:1366,height:850});
  console.log('Mobile Satin review, manual correction and retry passed');
  console.log('Corrupt upload, unsupported retry and MPO phone JPEG passed');
}
await p.setInputFiles('#file',fixture('visual_pilot/Denim_01.jpg'));
await p.waitForSelector('.chip'); console.log(await p.locator('.chip').allTextContents());
assert.equal(await p.locator('.chip').first().getAttribute('data-label'),'Denim');
await p.locator('.chip').first().click();
assert.equal(await p.inputValue('#fabric'),'Denim');
await p.selectOption('#fabric','Satin');await p.fill('#d0','24');await p.fill('#d1','6');await p.click('#find');await p.waitForSelector('#edit');console.log(await p.locator('#screen h2').textContent());
assert.match(await p.innerText('#rotateGuide'),/90°/);
assert.deepEqual(await p.locator('#chosenGuide svg text').allTextContents(),['24 cm','6 cm']);
await p.click('[data-save="Satin"]');await p.waitForFunction(()=>document.querySelector('#savedCount').textContent==='1');
await p.click('[data-vote=yes]');await p.waitForFunction(()=>document.querySelector('#feedback').textContent.includes('Thanks'));
await p.click('#saved');await p.click('[data-saved=Satin]');assert.equal(await p.innerText('dialog h2'),'Ribbon bookmark');await p.click('#close');
await p.click('#edit');await p.selectOption('#condition',{index:2});assert.equal(await p.isVisible('#find'),false);await p.selectOption('#condition',{index:1});await p.fill('#d1','2');await p.click('#find');console.log(await p.locator('#screen h2').textContent());
assert.equal(await p.locator('[data-vote]').count(),0);
await p.click('#back');await p.click('#camera');
await p.waitForSelector('#snap:enabled');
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
assert.equal(await p.locator('#cards .productPic').evaluateAll(nodes=>new Set(nodes.map(n=>n.style.cssText)).size),50);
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
await p.click('[data-option="Denim:2"]');assert.equal(await p.innerText('#chosenGuide h2'),'Mug coaster');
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

