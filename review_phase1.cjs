const {chromium}=require(process.env.PW_PATH);
const fs=require('node:fs'), {pathToFileURL}=require('node:url');
(async()=>{
 const browser=await chromium.launch({channel:'chrome',headless:true});
 try{
 for(const dir of ['visual_pilot','expanded','phase1/fabnet','phase1/open']){
 const imgs=fs.readdirSync(dir).filter(n=>n.endsWith('.jpg')).sort();
 const p=await browser.newPage({viewport:{width:900,height:100}});
 const name='phase1/review-'+dir.split('/').pop();
 fs.writeFileSync(name+'.html','<style>body{margin:0;display:grid;grid-template-columns:repeat(9,1fr);font:12px Arial}img{width:98px;height:84px;object-fit:contain}</style>'+imgs.map(n=>'<div><img src="../'+dir+'/'+n+'"><br>'+n.slice(0,-4)+'</div>').join(''));
 await p.goto(pathToFileURL(name+'.html').href);await p.screenshot({path:name+'.png',fullPage:true});await p.close()
 }
 }finally{await browser.close()}
})();
