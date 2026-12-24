const {chromium}=require(process.env.PW_PATH || 'playwright');
(async()=>{
const browser=await chromium.launch({channel:'chrome',headless:true,args:['--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream']});
try{
const p=await browser.newPage({viewport:{width:1366,height:850}});
p.on('pageerror',e=>console.log(e.message));
p.setDefaultTimeout(18000);
const url='http://127.0.0.1:8793';
const assert=require('node:assert/strict');
const email='sample@example.test',password=require('node:crypto').randomUUID();
await p.goto(url);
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
const session=(await p.context().cookies()).find(c=>c.name==='loop_session');
assert(session.httpOnly);
await p.reload();await p.click('#logout');await p.waitForURL(url+'/?mode=login');
assert.equal((await p.request.get(url+'/projects',{headers:{Cookie:'loop_session='+session.value}})).status(),401);
assert.equal((await p.request.post(url+'/register',{data:{email,password,name:'Test user'}})).status(),409);
await p.fill('#email',email);await p.fill('#password','incorrect password');await p.click('#submit');await p.waitForSelector('#message:not(:empty)');
assert.match(await p.innerText('#message'),/incorrect/);
await p.fill('#password',password);await p.click('#submit');await p.waitForURL(url+'/studio');
console.log('Account flow passed');
await p.setViewportSize({width:1366,height:850});
await p.waitForSelector('.swatch');await p.waitForTimeout(1300);
await p.screenshot({path:'desktop-check.png'});
await p.setInputFiles('#file','visual_pilot/Denim_01.jpg');
await p.waitForSelector('.chip'); console.log(await p.locator('.chip').allTextContents());
await p.selectOption('#fabric','Satin');await p.fill('#d0','24');await p.fill('#d1','6');await p.click('#find');await p.waitForSelector('#edit');console.log(await p.locator('#screen h2').textContent());
await p.click('[data-save="Satin"]');await p.waitForFunction(()=>document.querySelector('#savedCount').textContent==='1');
await p.click('[data-vote=yes]');await p.waitForFunction(()=>document.querySelector('#feedback').textContent.includes('Thanks'));
await p.click('#saved');await p.click('[data-saved=Satin]');assert.equal(await p.innerText('dialog h2'),'Ribbon bookmark');await p.click('#close');
await p.click('#edit');await p.selectOption('#condition',{index:2});assert.equal(await p.isVisible('#find'),false);await p.selectOption('#condition',{index:1});await p.fill('#d1','2');await p.click('#find');console.log(await p.locator('#screen h2').textContent());
await p.click('#back');await p.click('#camera');await p.click('#snap');await p.waitForSelector('#fabric');console.log('camera ok');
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
}finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})

