// Cross-language parity: run the exact in-browser inference code in Node,
// and compare every held-out prediction against the Python implementation.
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const {execFileSync} = require("node:child_process");
const html = fs.readFileSync(path.join(__dirname,"index.html"),"utf8");
const payload = JSON.parse(html.match(/<script id="payload" type="application\/json">([\s\S]*?)<\/script>/)[1]);
const code = html.match(/<script id="inference">([\s\S]*?)<\/script>/)[1];
const context = vm.createContext({});
vm.runInContext(code+"\nthis.predict = infer;", context);
const py = process.env.PYTHON || "python";
const fixture = JSON.parse(execFileSync(py,["-c",`import json,train
m=train.fit(train.rows(train.TRAIN))
print(json.dumps([{"text": t, "expected":train.predict(m,t)} for t,_ in train.rows(train.HOLDOUT)] + [{"text":t,"expected":train.predict(m,t)} for t in ["", "help", "?!", "quasar zeppelin"]]))`],{cwd:__dirname,encoding:"utf8"}));
for (const {text, expected} of fixture) {
  const actual = context.predict(payload.model,text);
  assert.equal(actual.label, expected.label, text);
  assert.equal(actual.review, expected.review, text);
  assert.ok(Math.abs(actual.coverage-expected.coverage)<1e-12, text);
  actual.probabilities.forEach((p,i)=>assert.ok(Math.abs(p-expected.probabilities[i])<1e-10,text));
}
console.log("PASS: Python/JavaScript parity on "+fixture.length+" tickets.");
