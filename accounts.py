"""Local accounts and opaque, revocable sessions for the loopback studio."""
import hashlib
import os
import re
import secrets
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from threading import Lock

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, SecretStr

router = APIRouter()
home = Path(os.environ.get('LOCALAPPDATA', Path.home())) / 'TextileLoopAI'
DB = home / 'accounts.sqlite3'
COOKIE = 'loop_session'
TTL = 12 * 3600
work = Lock()


def initialize():
    DB.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(DB)) as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS users(
          id INTEGER PRIMARY KEY, name TEXT NOT NULL, email TEXT UNIQUE NOT NULL,
          salt BLOB NOT NULL, password_hash BLOB NOT NULL);
        CREATE TABLE IF NOT EXISTS sessions(
          token BLOB PRIMARY KEY, user_id INTEGER NOT NULL, expires INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS scans(
          id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, result TEXT, created INTEGER NOT NULL);
        CREATE INDEX IF NOT EXISTS scan_owner ON scans(user_id,id);
        CREATE TABLE IF NOT EXISTS saved(
          user_id INTEGER NOT NULL, label TEXT NOT NULL, PRIMARY KEY(user_id,label));
        CREATE TABLE IF NOT EXISTS feedback(
          id INTEGER PRIMARY KEY, user_id INTEGER, label TEXT, helpful INTEGER, created INTEGER);
        """)


def digest(token):
    return hashlib.sha256(token.encode()).digest()


def current(request: Request):
    token = request.cookies.get(COOKIE)
    if not token:
        return None
    with closing(sqlite3.connect(DB)) as db:
        row = db.execute('SELECT users.id FROM sessions JOIN users ON users.id=user_id '
                         'WHERE token=? AND expires>?', (digest(token), time.time())).fetchone()
    return row[0] if row else None


def required(request: Request):
    uid = current(request)
    if not uid:
        raise HTTPException(401, 'Sign in to continue.')
    return uid


class Credentials(BaseModel):
    name: str = ''
    email: str
    password: SecretStr


def derive(password, salt):
    with work:
        return hashlib.scrypt(password.encode(), salt=salt, n=2**15, r=8,
                              p=3, maxmem=64*1024*1024, dklen=32)


@router.post('/register')
@router.post('/login')
def authenticate(data: Credentials, request: Request, response: Response):
    email = data.email.strip().casefold()
    password = data.password.get_secret_value()
    name = data.name.strip()
    if len(email)>254 or not re.fullmatch(r'[^@\s]+@[^@\s]+\.[^@\s]+', email):
        raise HTTPException(422, 'Enter a valid email address.')
    if not 1 <= len(password) <= 128:
        raise HTTPException(422, 'Enter a password of up to 128 characters.')
    with closing(sqlite3.connect(DB)) as db, db:
        if request.url.path == '/register':
            if not 1 <= len(name) <= 60:
                raise HTTPException(422, 'Enter a name of up to 60 characters.')
            if len(password)<12 or not password.strip():
                raise HTTPException(422, 'Use at least 12 characters for your password.')
            salt = secrets.token_bytes(16)
            try:
                uid = db.execute('INSERT INTO users(name,email,salt,password_hash) VALUES(?,?,?,?)',
                                 (name,email,salt,derive(password,salt))).lastrowid
            except sqlite3.IntegrityError:
                raise HTTPException(409, 'This email is already registered. Try signing in.')
        else:
            row = db.execute('SELECT id,name,salt,password_hash FROM users WHERE email=?',(email,)).fetchone()
            check = derive(password,row[2] if row else bytes(16))
            if not row or not secrets.compare_digest(check,row[3]):
                raise HTTPException(401, 'Email or password is incorrect.')
            uid,name = row[:2]
        token = secrets.token_urlsafe(32)
        now = int(time.time())
        db.execute('DELETE FROM sessions WHERE expires<=? OR token=?',
                   (now,digest(request.cookies.get(COOKIE,''))))
        db.execute('INSERT INTO sessions VALUES(?,?,?)',(digest(token),uid,now+TTL))
    response.set_cookie(COOKIE,token,max_age=TTL,httponly=True,samesite='strict')
    return {'name':name}


@router.post('/logout')
def logout(request: Request, response: Response):
    with closing(sqlite3.connect(DB)) as db, db:
        db.execute('DELETE FROM sessions WHERE token=?',(digest(request.cookies.get(COOKIE,'')),))
    response.delete_cookie(COOKIE,httponly=True,samesite='strict')
    return {'signed_out':True}

def record_scan(uid, matches):
    with closing(sqlite3.connect(DB)) as db, db:
        db.execute('INSERT INTO scans(user_id,result,created) VALUES(?,?,?)',
                   (uid, ','.join(matches), int(time.time())))


@router.get('/dashboard')
def dashboard(uid: int = Depends(required)):
    with closing(sqlite3.connect(DB)) as db:
        name,email=db.execute('SELECT name,email FROM users WHERE id=?',(uid,)).fetchone()
        saved=[r[0] for r in db.execute('SELECT label FROM saved WHERE user_id=? ORDER BY label',(uid,))]
        count=db.execute('SELECT count(*) FROM scans WHERE user_id=?',(uid,)).fetchone()[0]
        history=[dict(matches=s.split(',') if s else [], created=t) for s,t in db.execute(
            'SELECT result,created FROM scans WHERE user_id=? ORDER BY id DESC LIMIT 10',(uid,))]
    return dict(name=name,email=email,saved=saved,count=count,history=history)


class Profile(BaseModel):
    name: str


@router.post('/profile')
def profile(data: Profile, uid: int = Depends(required)):
    name=data.name.strip()
    if not 1<=len(name)<=60:
        raise HTTPException(422,'Enter a display name.')
    with closing(sqlite3.connect(DB)) as db, db:
        db.execute('UPDATE users SET name=? WHERE id=?',(name,uid))
    return dashboard(uid)


class Selection(BaseModel):
    label: str
    value: bool


@router.post('/saved')
@router.post('/feedback')
def selection(data: Selection, request: Request, uid: int = Depends(required)):
    from catalog import CATALOG as PROJECTS
    if data.label not in PROJECTS:
        raise HTTPException(422,'Unknown fabric.')
    with closing(sqlite3.connect(DB)) as db, db:
        if request.url.path=='/feedback':
            db.execute('INSERT INTO feedback(user_id,label,helpful,created) VALUES(?,?,?,?)',
                       (uid,data.label,data.value,int(time.time())))
        elif data.value:
            db.execute('INSERT OR IGNORE INTO saved VALUES(?,?)',(uid,data.label))
        else:
            db.execute('DELETE FROM saved WHERE user_id=? AND label=?',(uid,data.label))
    return dashboard(uid)
