const el=id=>document.getElementById(id);
const reduced=matchMedia('(prefers-reduced-motion: reduce)');
let login=false,busy=false;
function visibility(visible){
  el('password').type=visible?'text':'password';
  el('reveal').setAttribute('aria-label',visible?'Hide password':'Show password');
  el('slash').setAttribute('visibility',visible?'visible':'hidden');
}
function mode(next,animate=true){
  if(busy||next===login)return;
  login=next;
  const box=el('profile'),height=box.offsetHeight;
  document.body.classList.toggle('signin',login);
  el('login').setAttribute('aria-pressed',String(login));
  el('register').setAttribute('aria-pressed',String(!login));
  el('title').textContent=login?'Welcome back':'Create your account';
  document.title=el('title').textContent+' · Textile Loop AI';
  el('subtitle').textContent=login?'Sign in to open your fabric studio.':'Your account is stored on this computer.';
  el('question').textContent=login?'New to Textile Loop?':'Already registered?';
  el('swap').textContent=login?'Create an account':'Sign in';
  el('submit').textContent=login?'Sign in →':'Create account →';
  el('message').textContent='';
  el('name').disabled=login;
  box.hidden=login;
  el('password').value='';
  visibility(false);
  el('password').autocomplete=login?'current-password':'new-password';
  el('password').minLength=login?1:12;
  el('password').placeholder=login?'Enter your password':'At least 12 characters';
  history.replaceState(null,'',login?'/?mode=login':'/');
  if(animate&&!reduced.matches){
    const direction=login?1:-1;
    el('formBody').animate([{opacity:0,transform:'translateX('+direction*22+'px)'},{opacity:1,transform:'none'}],{duration:360,easing:'ease-out'});
    const shift=login?height:-box.offsetHeight;
    el('account').animate([{transform:'translateY('+shift*.45+'px)'},{transform:'none'}],{duration:330,easing:'ease-out'});
  }
}
el('login').onclick=()=>mode(true);
el('register').onclick=()=>mode(false);
el('swap').onclick=()=>mode(!login);
el('reveal').onclick=()=>visibility(el('password').type==='password');
el('account').onsubmit=async event=>{
  event.preventDefault();
  if(busy)return;
  busy=true;
  const submit=el('submit'),original=submit.textContent;
  submit.disabled=true;submit.textContent=login?'Signing in…':'Creating account…';
  el('message').textContent='';
  try{
    const result=await fetch(login?'/login':'/register',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(Object.fromEntries(new FormData(el('account'))))});
    const data=await result.json();
    if(!result.ok){
      el('message').textContent=typeof data.detail==='string'?data.detail:'Check your details and try again.';
      return;
    }
    el('password').value='';
    submit.textContent='Opening studio…';
    document.querySelector('.shell').classList.add('leaving');
    setTimeout(()=>location.replace('/studio'),reduced.matches?0:360);
    return;
  }catch{el('message').textContent='Could not reach the local server. Please try again.'}
  finally{
    if(!document.querySelector('.leaving')){
      busy=false;submit.disabled=false;submit.textContent=original;
    }
  }
};
mode(new URLSearchParams(location.search).get('mode')==='login',false);
window.addEventListener('pageshow',e=>{if(e.persisted)location.reload()});
