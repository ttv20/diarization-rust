// node wasm.mjs [--plain] [--threads N] [--repeat N] [--out DIR] SOUND.f32...: the .wasm files in build/ on whole recordings.
import { readFile, writeFile } from 'node:fs/promises'
import '../zipformer-rattle/tools/worker.mjs'
import { Dia } from '../web/dia.js'
const args = process.argv.slice(2), take = (name, n) => { const i = args.indexOf(name); return i < 0 ? [] : args.splice(i, n) }
const plain = take('--plain', 1).length, repeat = +(take('--repeat', 2)[1] ?? 1), threads = +(take('--threads', 2)[1] ?? 1), out = take('--out', 2)[1]
let used
const get = name => readFile(new URL('../build/' + (used = plain ? name.replace('-relaxed', '') : name), import.meta.url))
const file = await readFile(new URL('../build/speakers.dia', import.meta.url)), t = performance.now()
const engine = await Dia.load(file.buffer.slice(file.byteOffset, file.byteOffset + file.length), get, threads)
const load = performance.now() - t
for (const path of args) {
  const d = await readFile(path), x = new Float32Array(d.buffer.slice(d.byteOffset, d.byteOffset + d.length))
  let best = 1e9, first, spans
  for (let i = 0; i < repeat; i++) {
    const start = performance.now(), r = engine.open()
    await r.hear(x); spans = r.speakers(0); r.end()
    const took = performance.now() - start
    first ??= took; best = Math.min(best, took)
  }
  console.log(`${used} x${engine.threads}: ${path.split('/').pop()} ${(x.length / 16000).toFixed(1)} s in ${best.toFixed(0)} ms (first ${first.toFixed(0)}), ${(x.length / 16 / best).toFixed(0)} x real time, load ${load.toFixed(0)} ms, memory ${(engine.memory.buffer.byteLength / 2 ** 20).toFixed(0)} MB, ${new Set(spans.map(s => s.speaker)).size} speakers`)
  if (out) await writeFile(`${out}/${path.split('/').pop().replace('.f32', '.tsv')}`, spans.map(s => `${s.start}\t${s.end}\t${s.speaker}\n`).join(''))
}
engine.close(); process.exit(0)
