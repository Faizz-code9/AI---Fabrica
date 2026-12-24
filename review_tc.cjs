const {chromium}=require(process.env.PW_PATH);
const fs=require('node:fs'), {pathToFileURL}=require('node:url');
(async()=>{
 const browser=await chromium.launch({channel:'chrome',headless:true});
 try{
 const imgs=JSON.parse(fs.readFileSync('phase1/review-tc.json'));
 for(let start=0;start<imgs.length;start+=140){
 const p=await browser.newPage({viewport:{width:980,height:100}});
 const name='phase1/review-tc'+start;
 fs.writeFileSync(name+'.html','<style>body{margin:0;display:grid;grid-template-columns:repeat(14,1fr);font:11px Arial}img{width:69px;height:69px}</style>'+imgs.slice(start,start+140).map(n=>'<div><img src="textileclass/'+n+'"><br>'+n.slice(6,10)+'</div>').join(''));
 await p.goto(pathToFileURL(name+'.html').href);await p.screenshot({path:name+'.png',fullPage:true});await p.close()
 }
 }finally{await browser.close()}
})();
