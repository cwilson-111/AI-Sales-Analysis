"use strict";

const $ = (id) => document.getElementById(id);
const STAGES = {
  uploading: "Reading the file",
  waiting: "Waiting for the call before it",
  listening: "Writing down what was said and who said it",
  reading: "Working out the summary and score",
};
// Each: { key, title, status, result, error, audio, started }
const calls = [];
let current = null;

function element(tag, text, className) {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (className) el.className = className;
  return el;
}

function clock(seconds) {
  const s = Math.max(0, Math.floor(seconds));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

function notice(text) {
  $("notice").textContent = text;
  $("notice").hidden = !text;
}

function drawList() {
  $("calls").replaceChildren(...calls.map((call) => {
    const button = element("button");
    button.type = "button";
    button.setAttribute("aria-current", String(call === current));
    const state = call.result ? call.result.analysis.close_likelihood
      : call.status === "failed" ? "Failed" : "…";
    button.append(element("span", call.title), element("span", state));
    button.addEventListener("click", () => show(call));
    const item = element("li");
    item.append(button);
    return item;
  }));
}

function fill(id, items, empty) {
  const texts = items.length ? items : [empty];
  $(id).replaceChildren(...texts.map((text) => element("li", text)));
}

function drawTurns(call) {
  const { turns, transcript } = call.result;
  if (!turns.length) {
    $("turns").replaceChildren(element("li", transcript, "plain"));
    return;
  }
  $("turns").replaceChildren(...turns.map((turn) => {
    const item = element("li", undefined, turn.speaker === "Customer" ? "customer" : "rep");
    const who = element("div", turn.speaker, "who");
    const time = element(call.audio ? "button" : "span", clock(turn.start));
    if (call.audio) {
      time.type = "button";
      time.setAttribute("aria-label", `Play from ${clock(turn.start)}`);
      time.addEventListener("click", () => {
        $("audio").currentTime = turn.start;
        $("audio").play();
      });
    }
    who.append(time);
    item.append(who, element("p", turn.text));
    return item;
  }));
}

function drawResult(call) {
  const { analysis, model, duration_seconds: length, took_seconds: took } = call.result;
  $("title").textContent = call.title;
  $("score").textContent = analysis.close_likelihood;
  $("marker").style.left = `${analysis.close_likelihood}%`;
  $("summary").textContent = analysis.summary;
  $("sentiment").textContent = analysis.sentiment[0].toUpperCase() + analysis.sentiment.slice(1);
  $("interest").textContent = `${analysis.customer_interest} of 100`;
  $("length").textContent = clock(length);
  fill("objections", analysis.objections, "None heard on this call.");
  fill("steps", analysis.next_steps, "None agreed on this call.");
  drawTurns(call);
  const audio = $("audio");
  audio.pause();
  audio.hidden = !call.audio;
  if (call.audio) audio.src = call.audio;
  else audio.removeAttribute("src");
  $("made").textContent = `Analyzed in ${Math.round(took)} seconds with ${model}. `
    + "Speech recognition and speaker labels can be wrong.";
}

function drawProgress() {
  if (!current || current.result) return;
  const failed = current.status === "failed";
  $("progress-title").textContent = current.title;
  $("stage").textContent = failed ? current.error : STAGES[current.status];
  document.querySelector("progress").hidden = failed;
  $("elapsed").textContent = failed ? "" : `${clock((Date.now() - current.started) / 1000)} so far`;
}

function show(call) {
  current = call;
  drawList();
  $("result").hidden = !call.result;
  $("progress").hidden = Boolean(call.result);
  if (call.result) drawResult(call);
  else drawProgress();
}

async function answer(response) {
  const body = await response.json();
  if (!response.ok) throw new Error(body.error);
  return body;
}

async function follow(call, id) {
  while (call.status !== "done" && call.status !== "failed") {
    await new Promise((resolve) => setTimeout(resolve, 1000));
    const { status, result, error } = await answer(await fetch(`/api/calls/${id}`));
    Object.assign(call, { status, result, error });
  }
}

async function analyze(file) {
  notice("");
  const call = {
    title: file.name, status: "uploading", started: Date.now(), audio: URL.createObjectURL(file),
  };
  calls.unshift(call);
  show(call);
  try {
    const { id } = await answer(await fetch("/api/calls", {
      method: "POST",
      headers: {
        "X-SCA-Demo": "1",
        "X-File-Name": encodeURIComponent(file.name),
        "Content-Type": "application/octet-stream",
      },
      body: file,
    }));
    call.status = "waiting";
    await follow(call, id);
  } catch (error) {
    call.status = "failed";
    call.error = error instanceof TypeError
      ? "The demo stopped answering. Check that its window is still open." : error.message;
  }
  if (current === call) show(call);
  else drawList();
}

$("file").addEventListener("change", (event) => {
  for (const file of event.target.files) analyze(file);
  event.target.value = "";
});
// A file dropped beside the box would otherwise replace the page.
for (const type of ["dragover", "drop"]) {
  window.addEventListener(type, (event) => event.preventDefault());
}
window.addEventListener("dragover", () => $("drop").classList.add("over"));
window.addEventListener("dragleave", (event) => {
  if (!event.relatedTarget) $("drop").classList.remove("over");
});
window.addEventListener("drop", (event) => {
  $("drop").classList.remove("over");
  if (!event.dataTransfer.files.length) return notice("Drop a recording file.");
  for (const file of event.dataTransfer.files) analyze(file);
});
setInterval(drawProgress, 500);

fetch("/api/samples").then(answer).then((samples) => {
  calls.push(...samples.map((sample) => ({ ...sample, status: "done" })));
  if (!current && calls.length) show(calls[0]);
  else drawList();
}).catch(() => notice("The sample calls couldn't be loaded."));
