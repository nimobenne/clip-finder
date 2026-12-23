"""A self-contained, blind local annotation page. Only its owner creates marks."""

import html
import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import quote

from clip_finder.transcript import sentences_from


def mark_page(video: Path, transcript: dict[str, Any], output: Path = Path("out/marks")) -> Path:
    sentences = sentences_from(transcript)
    payload = {
        "video_id": video.stem, "media_sha1": transcript["media_sha1"],
        "sentences": [{"number": s.number, "start": s.start, "end": s.end, "text": s.text}
                      for s in sentences],
    }
    data = json.dumps(payload, ensure_ascii=True).replace("<", "\\u003c")
    relative_video = Path(os.path.relpath(video.resolve(), output.resolve())).as_posix()
    page = TEMPLATE.replace("__DATA__", data).replace(
        "__VIDEO__", html.escape(quote(relative_video, safe="/"), quote=True),
    ).replace("__NAME__", html.escape(video.stem))
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"{video.stem}.html"
    target.write_text(page, encoding="utf-8")
    return target


TEMPLATE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Mark moments: __NAME__</title>
<style>
* {box-sizing:border-box} body {font:17px/1.5 system-ui;margin:0;color:#202020;background:#fafafa}
main {max-width:1280px;margin:auto;padding:20px} h1 {font-size:1.7rem;margin:0 0 8px}
.layout {display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:24px}
video {width:100%;max-height:45vh;background:#111} button,input,textarea {font:inherit}
button {min-height:44px;cursor:pointer;padding:8px 12px;border:1px solid #777;border-radius:4px}
button:focus-visible,textarea:focus-visible {outline:3px solid #2463bb;outline-offset:2px}
textarea {width:100%;min-height:80px} .controls {display:flex;gap:8px;flex-wrap:wrap;margin:12px 0}
#sentences {max-height:75vh;overflow:auto;padding:4px} #sentences button {display:block;
width:100%;text-align:left;margin:0 0 7px;background:white}
#sentences button.selected {border:2px solid #2463bb;background:#eaf2ff}
#sentences button.range {background:#e9f6e9} #status {min-height:1.5em} li {margin-bottom:12px}
@media(max-width:700px) {.layout{grid-template-columns:1fr} #sentences{max-height:45vh}}
</style>
<main><h1>Mark moments: __NAME__</h1>
<p>Choose moments before looking at automated suggestions. Click a sentence to play it.
Set the first and last sentence, explain your choice, then add the moment.</p>
<div class="layout"><section aria-label="Video and moment controls">
<video id="video" controls preload="metadata" src="__VIDEO__"></video>
<p id="range">No range selected. Moments must last 20 to 75 seconds.</p>
<div class="controls"><button id="set-start">Set start</button><button id="set-end">Set end</button>
<button id="preview">Play range</button></div>
<label for="reason">Why is this a good moment?</label><textarea id="reason"></textarea>
<div class="controls"><button id="add">Add moment</button>
<button id="export">Export marks</button></div>
<p id="status" role="status" aria-live="polite"></p>
<p>Export saves <strong>__NAME__.json</strong>. Move it into
<code>data/marks/__NAME__.json</code> in this project. The page never uploads anything.
Keep this page open until you export. Refreshing clears marks you have not exported.</p>
<h2>Your moments</h2><ol id="marks"></ol></section>
<section aria-label="Numbered sentences"><h2>Sentences</h2><div id="sentences"></div></section>
</div></main>
<script id="data" type="application/json">__DATA__</script>
<script>
'use strict';
const data=JSON.parse(document.getElementById('data').textContent);
const player=document.getElementById('video'), sentenceList=document.getElementById('sentences');
const status=document.getElementById('status'), reason=document.getElementById('reason');
let selected=null, first=null, last=null, stopAt=null;
const marks=[]; let unsaved=false;
addEventListener('beforeunload',event=>{if(unsaved)event.preventDefault()});
function say(text){status.textContent=text}
function refresh(){
  document.getElementById('range').textContent=first&&last?
    `Sentences ${first.number} to ${last.number}: ${(last.end-first.start).toFixed(1)} seconds`:
    `Start: ${first?first.number:'unset'}, end: ${last?last.number:'unset'}`;
  for(const button of sentenceList.children){
    const n=Number(button.dataset.sentence);
    button.classList.toggle('selected',selected!==null&&n===selected.number);
    button.classList.toggle('range',first&&last&&n>=first.number&&n<=last.number);
    button.setAttribute('aria-pressed',String(selected!==null&&n===selected.number));
  }
}
for(const sentence of data.sentences){
  const button=document.createElement('button'); button.type='button';
  button.dataset.sentence=sentence.number;
  button.textContent=`${sentence.number}. [${sentence.start.toFixed(1)}s] ${sentence.text}`;
  button.onclick=()=>{selected=sentence;stopAt=null;player.currentTime=sentence.start;
    player.play().catch(()=>say('Press play on the video.'));refresh()};
  sentenceList.append(button);
}
document.getElementById('set-start').onclick=()=>{
  if(!selected)return say('Click a sentence first.');first=selected;refresh();say('Start set.')};
document.getElementById('set-end').onclick=()=>{
  if(!selected)return say('Click a sentence first.');last=selected;refresh();say('End set.')};
function validRange(){
  if(!first||!last||last.number<first.number){say('Choose a start and a later end.');return false}
  const duration=last.end-first.start;
  if(duration<20||duration>75){say('Choose a range lasting 20 to 75 seconds.');return false}
  return true;
}
document.getElementById('preview').onclick=()=>{
  if(!validRange())return;player.currentTime=first.start;stopAt=last.end;
  player.play().catch(()=>say('Press play on the video.'));
};
player.addEventListener('timeupdate',()=>{
  if(stopAt!==null&&player.currentTime>=stopAt){player.pause();stopAt=null}
});
function showMarks(){
  const list=document.getElementById('marks');list.replaceChildren();
  marks.forEach((mark,index)=>{
    const li=document.createElement('li'), remove=document.createElement('button');
    const label=`${mark.start_sentence}-${mark.end_sentence}: ${mark.reason} `;
    li.append(document.createTextNode(label));
    remove.textContent='Remove';remove.onclick=()=>{marks.splice(index,1);showMarks()};
    li.append(remove);list.append(li);
  });
}
document.getElementById('add').onclick=()=>{
  if(!validRange())return;
  if(!reason.value.trim())return say('Write a reason first.');
  if(marks.some(m=>m.end>first.start&&m.start<last.end))
    return say('This overlaps an existing moment.');
  marks.push({start_sentence:first.number,end_sentence:last.number,
    start:first.start,end:last.end,reason:reason.value.trim()});
  unsaved=true;showMarks();reason.value='';say('Moment added. Export when you finish.');
};
document.getElementById('export').onclick=()=>{
  if(!marks.length)return say('Add at least one moment before exporting.');
  const payload={version:1,video_id:data.video_id,media_sha1:data.media_sha1,
    marks:[...marks].sort((a,b)=>a.start-b.start)};
  const url=URL.createObjectURL(new Blob([JSON.stringify(payload,null,2)+'\\n'],
    {type:'application/json'}));
  const link=document.createElement('a');link.href=url;link.download=data.video_id+'.json';
  link.click();unsaved=false;setTimeout(()=>URL.revokeObjectURL(url),1000);
  say('Exported. Move the file to data/marks/.');
};
</script></html>
"""
